#pragma once
#include "../../common/kdtree/constants.cuh"
#include "../../common/kdtree/data.cuh"

enum ValidationCounter {
    THREADS_COMPLETED,
    CHECKS_PASSED,
    CHECKS_FAILED,
    NUM_VALIDATION_COUNTERS
};

constexpr uint32_t EMPTY_SLOT_INDEX = 0xFFFFFFFFu;

// Thread i answers query i * stride: stride 1 for the measured launch, larger for the validation launch.
struct QueryLaunch {
    const Point<3> *tree;
    uint32_t        num_points;
    const float    *query_positions;
    int             count;
    int             stride;
    uint32_t       *validation; // only used by VALIDATE=true kernels
};

__device__ __inline__ void load_query(const QueryLaunch &args, const int i, float qp[3]) {
    const size_t q = (size_t)i * args.stride;
    qp[0] = args.query_positions[q * 3 + 0];
    qp[1] = args.query_positions[q * 3 + 1];
    qp[2] = args.query_positions[q * 3 + 2];
}

// Each candidate packs the squared distance in its high 32 bits and the point index in its low 32 bits.
__device__ __inline__ uint32_t candidate_index(const uint64_t candidate) {
    return static_cast<uint32_t>(candidate);
}

__device__ __inline__ float candidate_distance(const uint64_t candidate) {
    return __uint_as_float(static_cast<uint32_t>(candidate >> 32));
}

// S is a correct KNN iff it holds min(K, N) distinct valid indices and every point strictly closer than the K-th
// distance is in S. Ties at exactly the K-th distance are interchangeable.
template<int K_VAL>
__device__ __inline__ bool check_knn(
    const Point<3> *tree, size_t num_points,
    const float *qp,
    const uint64_t *candidates)
{
    const size_t expected_neighbors = num_points < K_VAL ? num_points : K_VAL;
    size_t returned_neighbors = 0;
    float kth_distance = 0.f;

    for (int k = 0; k < K_VAL; k++) {
        const uint32_t idx = candidate_index(candidates[k]);
        if (idx == EMPTY_SLOT_INDEX) continue;
        if (idx >= num_points) return false;

        const float distance = tree[idx].dist2(qp);
        if (candidate_distance(candidates[k]) != distance) return false;

        for (int j = 0; j < k; j++)
            if (candidate_index(candidates[j]) == idx) return false;

        kth_distance = fmaxf(kth_distance, distance);
        returned_neighbors++;
    }
    if (returned_neighbors != expected_neighbors) return false;

    size_t returned_closer = 0;
    for (int k = 0; k < K_VAL; k++)
        if (candidate_index(candidates[k]) != EMPTY_SLOT_INDEX && candidate_distance(candidates[k]) < kth_distance)
            returned_closer++;

    size_t all_closer = 0;
    for (size_t i = 0; i < num_points; i++)
        if (tree[i].dist2(qp) < kth_distance)
            all_closer++;

    return all_closer == returned_closer;
}

// Counts one passed/failed check. Only the validation launch (VALIDATE=true) calls this.
template<int K_VAL>
__device__ __inline__ void validate_knn(
    const Point<3> *tree, size_t num_points,
    const float *qp,
    const uint64_t *my_candidates,
    uint32_t *validation)
{
    atomicAdd(&validation[THREADS_COMPLETED], 1);
    if (check_knn<K_VAL>(tree, num_points, qp, my_candidates)) atomicAdd(&validation[CHECKS_PASSED], 1);
    else                                                       atomicAdd(&validation[CHECKS_FAILED], 1);
}
