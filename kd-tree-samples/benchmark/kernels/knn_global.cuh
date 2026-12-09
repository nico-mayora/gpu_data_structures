#pragma once
#include "../../common/kdtree/queries.cuh"
#include "../../common/kdtree/data.cuh"
#include "validation.cuh"

// Candidates are pre-allocated in global memory (cudaMalloc, outside the measured window).
// Each thread indexes into its own K-sized slice by its thread ID.
// This is the strategy used by the ray tracer.
template<int K_VAL, bool VALIDATE>
__global__ void knn_query_global(const QueryLaunch args, uint64_t *all_candidates)
{
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= args.count) return;

    float qp[3];
    load_query(args, i, qp);

    uint64_t *my_candidates = all_candidates + (size_t)i * K_VAL;
    HeapQueryResult<K_VAL> result(my_candidates);
    knn<Point<3>, HeapQueryResult<K_VAL>>(qp, args.tree, args.num_points, &result);

    if constexpr (VALIDATE)
        validate_knn<K_VAL>(args.tree, args.num_points, qp, my_candidates, args.validation);
}
