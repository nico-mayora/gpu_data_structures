#pragma once
#include "../../common/kdtree/queries.cuh"
#include "../../common/kdtree/data.cuh"
#include "validation.cuh"

// Each thread declares its own candidate array as a local variable.
// These live in registers or spill to local memory.
// VALIDATE=false is the measured kernel; VALIDATE=true is launched separately, after measuring, on a subset of queries.
template<int K_VAL, bool VALIDATE>
__global__ void knn_query_local(const QueryLaunch args)
{
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= args.count) return;

    float qp[3];
    load_query(args, i, qp);

    uint64_t my_candidates[K_VAL];
    HeapQueryResult<K_VAL> result(my_candidates);
    knn<Point<3>, HeapQueryResult<K_VAL>>(qp, args.tree, args.num_points, &result);

    if constexpr (VALIDATE)
        validate_knn<K_VAL>(args.tree, args.num_points, qp, my_candidates, args.validation);
}
