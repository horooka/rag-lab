#include "rag/query.hpp"

#include <string>

namespace rag {

QueryAnalysis analyze_query(const std::string& query) {
    QueryAnalysis analysis;
    analysis.raw = query;
    analysis.kind = classify_query(query);
    analysis.subtokens = identifier_subtokens(query);
    if (is_lexical_query(analysis.kind) && !analysis.subtokens.empty()) {
        analysis.expanded_query = query;
        for (const auto& token : analysis.subtokens) {
            analysis.expanded_query.push_back(' ');
            analysis.expanded_query += token;
        }
    } else {
        analysis.expanded_query = query;
    }
    return analysis;
}

}  // namespace rag
