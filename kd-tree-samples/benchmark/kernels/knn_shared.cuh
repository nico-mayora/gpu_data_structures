#pragma once
#include "../../common/kdtree/queries.cuh"
#include "../../common/kdtree/data.cuh"
#include "validation.cuh"

// Candidates live in shared memory, partitioned per-thread within each block.
// The host picks threads per block so that threads * K * 8 B fits in the shared memory limit.
template<int K_VAL, bool VALIDATE>
__global__ void knn_query_shared(const QueryLaunch args)
{
    extern __shared__ uint64_t block_candidates[];

    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= args.count) return;

    float qp[3];
    load_query(args, i, qp);

    uint64_t *my_candidates = block_candidates + threadIdx.x * K_VAL;
    HeapQueryResult<K_VAL> result(my_candidates);
    knn<Point<3>, HeapQueryResult<K_VAL>>(qp, args.tree, args.num_points, &result);

    if constexpr (VALIDATE)
        validate_knn<K_VAL>(args.tree, args.num_points, qp, my_candidates, args.validation);
}
