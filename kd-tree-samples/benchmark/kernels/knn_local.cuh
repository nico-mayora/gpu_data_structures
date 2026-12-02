#pragma once
#include "../../common/kdtree/queries.cuh"
#include "../../common/kdtree/data.cuh"
#include "validation.cuh"

// Each thread declares its own candidate array as a local variable.
// These live in registers or spill to local memory.
template<int K_VAL>
__global__ void knn_query_local(
    const Point<3> *tree,
    const size_t    num_points,
    const float    *query_positions,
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

    uint64_t my_candidates[K_VAL];
    HeapQueryResult<K_VAL> result(my_candidates);
    knn<Point<3>, HeapQueryResult<K_VAL>>(qp, tree, num_points, &result);

    validate_knn<K_VAL>(tree, num_points, qp, my_candidates, validation, tid, num_queries, num_validated_queries);
}
