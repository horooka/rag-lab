#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "rag/config.hpp"
#include "rag/encoding.hpp"
#include "rag/types.hpp"

namespace rag {

struct ExtractedBlock {
        std::string kind; // heading, paragraph, list, table, page, ...
        std::string text;
        int level = 0;      // heading level when kind == "heading"
        std::string anchor; // heading path / page / slide identifier
};

struct ExtractedDocument {
        std::string text;                   // canonical UTF-8 text or Markdown
        std::vector<ExtractedBlock> blocks; // optional structure hints
        std::string title;                  // optional document title
        std::string extractor; // extractor type that produced this document
        std::vector<std::string> warnings;
};

// Converts raw file bytes of a particular format into canonical UTF-8 text
// (usually Markdown for rich documents). Chunkers operate on this text.
class Extractor {
    public:
        virtual ~Extractor() = default;
        virtual ExtractedDocument extract(const SourceFile &file,
                                          std::string_view raw_bytes) = 0;
};

// Decodes plain text sources (UTF-8/BOM/UTF-16/fallback encodings) and
// normalizes CRLF line endings.
class TextExtractor : public Extractor {
    public:
        explicit TextExtractor(EncodingRules rules = {});
        ExtractedDocument extract(const SourceFile &file,
                                  std::string_view raw_bytes) override;

    private:
        EncodingRules rules_;
};

struct DocxOptions {
        size_t max_entries = 4096;
        size_t max_entry_bytes = 32 * 1024 * 1024;
        size_t max_total_uncompressed_bytes = 64 * 1024 * 1024;
        size_t max_text_bytes = 16 * 1024 * 1024;
};

// Extracts OOXML .docx documents into Markdown: heading styles become
// Markdown headings, tables become pipe tables, numbered/bulleted paragraphs
// become list items. ZIP/XML size and depth limits guard against hostile
// documents.
class DocxExtractor : public Extractor {
    public:
        explicit DocxExtractor(DocxOptions options = {});
        ExtractedDocument extract(const SourceFile &file,
                                  std::string_view raw_bytes) override;

    private:
        DocxOptions options_;
};

// Dispatches each file to the first matching extractor rule. A text extractor
// is used when no rule matches.
class ExtractorRegistry : public Extractor {
    public:
        explicit ExtractorRegistry(EncodingRules fallback_encodings = {});
        ~ExtractorRegistry() override;

        void add(std::string pattern, std::shared_ptr<Extractor> extractor);
        void set_fallback(std::shared_ptr<Extractor> extractor);

        ExtractedDocument extract(const SourceFile &file,
                                  std::string_view raw_bytes) override;

    private:
        struct Rule {
                std::string pattern;
                std::shared_ptr<Extractor> extractor;
        };
        std::vector<Rule> rules_;
        std::shared_ptr<Extractor> fallback_;
};

// Builds the built-in extractor set when `profiles` is empty (`*.docx` ->
// docx, fallback -> text), otherwise uses the configured rules. Rules are
// evaluated in order.
std::unique_ptr<Extractor>
make_extractor_registry(const EncodingRules &encodings,
                        const std::vector<ExtractorProfile> &profiles);

} // namespace rag
