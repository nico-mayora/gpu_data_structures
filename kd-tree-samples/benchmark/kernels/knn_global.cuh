#pragma once
#include "../../common/kdtree/queries.cuh"
#include "../../common/kdtree/data.cuh"
#include "validation.cuh"

// Candidates are pre-allocated in global memory (cudaMalloc).
// Each thread indexes into its own K-sized slice by global thread ID.
// This is the strategy used by the ray tracer.
template<int K_VAL>
__global__ void knn_query_global(
    const Point<3> *tree,
    const size_t    num_points,
    const float    *query_positions,
    uint64_t       *all_candidates,
    const int       num_queries,
    const int       num_validated_queries,
    uint32_t       *validation)
{
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_queries) return;

    const float qp[3] = {
        query_positions[tid * 3 + 0],
        query_positions[tid * 3 + 1],
        query_positions[tid * 3 + 2]
    };

    uint64_t *my_candidates = all_candidates + (size_t)tid * K_VAL;
    HeapQueryResult<K_VAL> result(my_candidates);
    knn<Point<3>, HeapQueryResult<K_VAL>>(qp, tree, num_points, &result);

    validate_knn<K_VAL>(tree, num_points, qp, my_candidates, validation, tid, num_queries, num_validated_queries);
}
