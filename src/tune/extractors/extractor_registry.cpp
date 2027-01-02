#include "rag/extractor.hpp"

#include <filesystem>
#include <stdexcept>

#include "rag/util.hpp"

namespace rag {

namespace {

std::string normalize_line_endings(std::string_view content) {
    std::string out;
    out.reserve(content.size());
    for (size_t i = 0; i < content.size(); ++i) {
        if (content[i] == '\r' && i + 1 < content.size() &&
            content[i + 1] == '\n') {
            continue;
        }
        out.push_back(content[i]);
    }
    return out;
}

} // namespace

TextExtractor::TextExtractor(EncodingRules rules) : rules_(std::move(rules)) {}

ExtractedDocument TextExtractor::extract(const SourceFile &file,
                                         std::string_view raw_bytes) {
    ExtractedDocument document;
    document.extractor = "text";
    document.text = normalize_line_endings(
        decode_source(std::string(raw_bytes), file.rel_path, rules_));
    return document;
}

ExtractorRegistry::ExtractorRegistry(EncodingRules fallback_encodings)
    : fallback_(
          std::make_shared<TextExtractor>(std::move(fallback_encodings))) {}

ExtractorRegistry::~ExtractorRegistry() = default;

void ExtractorRegistry::add(std::string pattern,
                            std::shared_ptr<Extractor> extractor) {
    if (pattern.empty() || !extractor) {
        throw std::invalid_argument("invalid extractor rule");
    }
    rules_.push_back({std::move(pattern), std::move(extractor)});
}

void ExtractorRegistry::set_fallback(std::shared_ptr<Extractor> extractor) {
    if (!extractor) {
        throw std::invalid_argument("extractor fallback must not be null");
    }
    fallback_ = std::move(extractor);
}

ExtractedDocument ExtractorRegistry::extract(const SourceFile &file,
                                             std::string_view raw_bytes) {
    const std::string path = lower_ascii(file.rel_path);
    const std::string filename =
        lower_ascii(std::filesystem::path(path).filename().string());
    for (const auto &rule : rules_) {
        const std::string pattern = lower_ascii(rule.pattern);
        if (wildcard_match(pattern, path) ||
            wildcard_match(pattern, filename)) {
            return rule.extractor->extract(file, raw_bytes);
        }
    }
    return fallback_->extract(file, raw_bytes);
}

std::unique_ptr<Extractor>
make_extractor_registry(const EncodingRules &encodings,
                        const std::vector<ExtractorProfile> &profiles) {
    auto registry = std::make_unique<ExtractorRegistry>(encodings);

    auto make =
        [&encodings](
            const ExtractorProfile &profile) -> std::shared_ptr<Extractor> {
        if (profile.type == "text") {
            return std::make_shared<TextExtractor>(encodings);
        }
        if (profile.type == "docx") {
            return std::make_shared<DocxExtractor>();
        }
        throw std::invalid_argument("unknown extractor type: " + profile.type);
    };

    if (profiles.empty()) {
        ExtractorProfile docx;
        docx.match = "*.docx";
        docx.type = "docx";
        registry->add(docx.match, make(docx));
    } else {
        for (const auto &profile : profiles) {
            registry->add(profile.match, make(profile));
        }
    }
    return registry;
}

} // namespace rag
