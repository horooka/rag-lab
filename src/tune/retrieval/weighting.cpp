#include "rag/retrieval.hpp"

namespace rag {

RetrievalWeights resolve_weights(QueryKind kind, bool auto_weights,
                                 double dense_weight, double bm25_weight) {
    if (!auto_weights) {
        return {dense_weight, bm25_weight};
    }
    if (is_lexical_query(kind)) {
        return {0.3, 1.0};
    }
    return {1.0, 0.02};
}

}  // namespace rag
