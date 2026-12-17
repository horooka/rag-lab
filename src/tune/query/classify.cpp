#include "rag/query.hpp"

#include <algorithm>
#include <cctype>
#include <string>
#include <string_view>
#include <vector>

#include "rag/util.hpp"

namespace rag {

namespace {

bool looks_like_path_token(std::string_view token) {
    static const char* extensions[] = {
        ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx",
        ".py", ".pyi", ".pas", ".dpr", ".dpk", ".lpr", ".dfm",
        ".luau", ".lua", ".rs", ".md", ".json", ".yaml", ".yml",
        ".toml", ".txt", ".ts", ".tsx", ".js", ".jsx"};
    const std::string lower = lower_ascii(token);
    for (const char* extension : extensions) {
        if (ends_with(lower, extension)) {
            return true;
        }
    }
    return false;
}

bool has_identifier_feature(std::string_view token) {
    if (token.find('_') != std::string_view::npos ||
        token.find("::") != std::string_view::npos ||
        token.find("->") != std::string_view::npos ||
        token.find('.') != std::string_view::npos) {
        return true;
    }
    for (size_t i = 1; i < token.size(); ++i) {
        const auto prev = static_cast<unsigned char>(token[i - 1]);
        const auto current = static_cast<unsigned char>(token[i]);
        if (prev >= 'a' && prev <= 'z' && current >= 'A' && current <= 'Z') {
            return true;
        }
    }
    return false;
}

}  // namespace

bool is_lexical_query(QueryKind kind) {
    return kind != QueryKind::NaturalLanguage;
}

QueryKind classify_query(std::string_view query) {
    const std::string text = trim(query);
    if (text.empty()) {
        return QueryKind::NaturalLanguage;
    }
    const std::string lower = lower_ascii(text);

    if (text.find('\n') != std::string::npos ||
        lower.find("traceback") != std::string::npos ||
        lower.find("exception") != std::string::npos ||
        (lower.find(" at ") != std::string::npos &&
         lower.find(':') != std::string::npos)) {
        return QueryKind::StackTrace;
    }

    if (text.find('/') != std::string::npos ||
        text.find('\\') != std::string::npos) {
        return QueryKind::Path;
    }

    const auto parts = split(text, ' ');
    for (const auto& part : parts) {
        if (!part.empty() && looks_like_path_token(part)) {
            return QueryKind::Path;
        }
    }

    for (const auto& part : parts) {
        if (!part.empty() && has_identifier_feature(part)) {
            return QueryKind::Identifier;
        }
    }
    if (parts.size() <= 1) {
        return QueryKind::Identifier;
    }
    return QueryKind::NaturalLanguage;
}

}  // namespace rag
