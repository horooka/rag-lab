#include "rag/search.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <unordered_map>

#include "rag/query.hpp"
#include "rag/retrieval.hpp"
#include "rag/util.hpp"

namespace rag {

namespace {

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start)
        .count();
}

}  // namespace

Searcher::Searcher(Store& store, Embedder& embedder, SearchOptions options)
    : store_(store), embedder_(embedder), options_(std::move(options)) {}

SearchResult Searcher::search(const std::string& query) {
    SearchResult result;
    if (trim(query).empty()) {
        return result;
    }
    const bool use_dense = options_.mode != "bm25";
    std::vector<float> query_embedding;
    double embed_ms = 0.0;
    if (use_dense) {
        const auto embed_start = std::chrono::steady_clock::now();
        query_embedding = embedder_.embed_query(query);
        embed_ms = elapsed_ms(embed_start);
    }
    result = search_with_embedding(query, query_embedding);
    result.embed_ms = embed_ms;
    result.total_ms += embed_ms;
    return result;
}

SearchResult Searcher::search_with_embedding(
    const std::string& query,
    const std::vector<float>& query_embedding) {
    SearchResult result;
    const auto total_start = std::chrono::steady_clock::now();
    if (trim(query).empty()) {
        result.total_ms = elapsed_ms(total_start);
        return result;
    }

    const bool use_dense = options_.mode != "bm25";
    const bool use_bm25 = options_.mode != "dense";
    const bool has_filters = !options_.filters.repo.empty() ||
                             !options_.filters.lang.empty() ||
                             !options_.filters.path_prefix.empty() ||
                             options_.filters.after_ns.has_value() ||
                             options_.filters.before_ns.has_value();
    const int candidate_k =
        std::max(options_.candidate_k, options_.k) * (has_filters ? 5 : 1);

    const QueryAnalysis analysis = analyze_query(query);
    const RetrievalWeights weights = resolve_weights(
        analysis.kind, options_.auto_weights, options_.dense_weight,
        options_.bm25_weight);

    std::vector<RankedId> dense;
    if (use_dense) {
        const auto start = std::chrono::steady_clock::now();
        dense = store_.dense_search(query_embedding, candidate_k,
                                   options_.filters);
        result.dense_ms = elapsed_ms(start);
    }

    std::vector<RankedId> bm25;
    if (use_bm25) {
        const auto start = std::chrono::steady_clock::now();
        bm25 = store_.bm25_search(analysis.expanded_query, candidate_k,
                                  options_.filters);
        result.bm25_ms = elapsed_ms(start);
    }

    std::vector<std::pair<int64_t, double>> fused;
    if (use_dense && use_bm25) {
        fused = weighted_rrf(dense, bm25, options_.rrf_k, weights.dense_weight,
                             weights.bm25_weight);
    } else if (use_dense) {
        fused = weighted_rrf(dense, {}, options_.rrf_k, weights.dense_weight,
                             0.0);
    } else {
        fused = weighted_rrf({}, bm25, options_.rrf_k, 0.0,
                             weights.bm25_weight);
    }

    std::unordered_map<int64_t, int> dense_rank;
    std::unordered_map<int64_t, double> dense_score;
    for (size_t i = 0; i < dense.size(); ++i) {
        dense_rank[dense[i].id] = static_cast<int>(i + 1);
        dense_score[dense[i].id] = dense[i].score;
    }
    std::unordered_map<int64_t, int> bm25_rank;
    std::unordered_map<int64_t, double> bm25_score;
    for (size_t i = 0; i < bm25.size(); ++i) {
        bm25_rank[bm25[i].id] = static_cast<int>(i + 1);
        bm25_score[bm25[i].id] = bm25[i].score;
    }

    std::vector<int64_t> ids;
    ids.reserve(fused.size());
    for (const auto& [id, score] : fused) {
        (void)score;
        ids.push_back(id);
    }
    auto chunks = store_.chunks_by_ids(ids);
    std::unordered_map<int64_t, Chunk> by_id;
    by_id.reserve(chunks.size());
    for (auto& chunk : chunks) {
        by_id.emplace(chunk.id, std::move(chunk));
    }

    for (const auto& [id, score] : fused) {
        auto it = by_id.find(id);
        if (it == by_id.end()) {
            continue;
        }
        if (!chunk_matches(it->second, options_.filters)) {
            continue;
        }
        SearchHit hit;
        hit.chunk = it->second;
        hit.score = score;
        auto dense_it = dense_score.find(id);
        if (dense_it != dense_score.end()) {
            hit.dense_score = dense_it->second;
        }
        auto bm25_it = bm25_score.find(id);
        if (bm25_it != bm25_score.end()) {
            hit.bm25_score = bm25_it->second;
        }
        auto dr = dense_rank.find(id);
        if (dr != dense_rank.end()) {
            hit.dense_rank = dr->second;
        }
        auto br = bm25_rank.find(id);
        if (br != bm25_rank.end()) {
            hit.bm25_rank = br->second;
        }
        result.hits.push_back(std::move(hit));
        if (static_cast<int>(result.hits.size()) >= options_.k) {
            break;
        }
    }

    result.total_ms = elapsed_ms(total_start);
    return result;
}

std::vector<std::pair<int64_t, double>> Searcher::rrf_fuse(
    const std::vector<RankedId>& dense, const std::vector<RankedId>& bm25,
    double k, double dense_weight, double bm25_weight) {
    return weighted_rrf(dense, bm25, k, dense_weight, bm25_weight);
}

bool looks_like_identifier(const std::string& query) {
    return is_lexical_query(classify_query(query));
}

bool chunk_matches(const Chunk& chunk, const SearchFilters& filters) {
    if (!filters.repo.empty() && chunk.repo != filters.repo) {
        return false;
    }
    if (!filters.lang.empty() && chunk.lang != filters.lang) {
        return false;
    }
    if (!filters.path_prefix.empty() &&
        !starts_with(chunk.path, filters.path_prefix)) {
        return false;
    }
    if (filters.after_ns.has_value() &&
        chunk.mtime_ns < *filters.after_ns) {
        return false;
    }
    if (filters.before_ns.has_value() &&
        chunk.mtime_ns > *filters.before_ns) {
        return false;
    }
    return true;
}

}  // namespace rag
