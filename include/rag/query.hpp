#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace rag {

enum class QueryKind {
    NaturalLanguage,
    Identifier,
    Path,
    StackTrace,
};

struct QueryAnalysis {
    QueryKind kind = QueryKind::NaturalLanguage;
    std::string raw;
    std::vector<std::string> subtokens;
    std::string expanded_query;
};

QueryKind classify_query(std::string_view query);
QueryAnalysis analyze_query(const std::string& query);

std::vector<std::string> identifier_subtokens(std::string_view text);

// Expand camelCase identifiers in indexed text for FTS matching while keeping
// the original text intact.
std::string expand_text_for_fts(std::string_view text);

bool is_lexical_query(QueryKind kind);

}  // namespace rag
