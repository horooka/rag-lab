#include "rag/retrieval.hpp"

#include <algorithm>
#include <unordered_map>

namespace rag {

std::vector<std::pair<int64_t, double>> weighted_rrf(
    const std::vector<RankedId>& dense, const std::vector<RankedId>& bm25,
    double k, double dense_weight, double bm25_weight) {
    std::unordered_map<int64_t, double> scores;
    scores.reserve(dense.size() + bm25.size());
    for (size_t i = 0; i < dense.size(); ++i) {
        scores[dense[i].id] += dense_weight / (k + static_cast<double>(i + 1));
    }
    for (size_t i = 0; i < bm25.size(); ++i) {
        scores[bm25[i].id] += bm25_weight / (k + static_cast<double>(i + 1));
    }
    std::vector<std::pair<int64_t, double>> fused;
    fused.reserve(scores.size());
    for (const auto& [id, score] : scores) {
        fused.emplace_back(id, score);
    }
    std::sort(fused.begin(), fused.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) {
            return a.second > b.second;
        }
        return a.first < b.first;
    });
    return fused;
}

}  // namespace rag
