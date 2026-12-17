#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "rag/query.hpp"
#include "rag/store.hpp"

namespace rag {

struct RetrievalWeights {
    double dense_weight = 1.0;
    double bm25_weight = 0.02;
};

RetrievalWeights resolve_weights(QueryKind kind, bool auto_weights,
                                 double dense_weight, double bm25_weight);

std::vector<std::pair<int64_t, double>> weighted_rrf(
    const std::vector<RankedId>& dense, const std::vector<RankedId>& bm25,
    double k, double dense_weight, double bm25_weight);

}  // namespace rag
