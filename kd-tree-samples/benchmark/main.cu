#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include "../common/kdtree/builder.cuh"
#include "generators/cube.cuh"
#include "kernels/knn_local.cuh"
#include "kernels/knn_global.cuh"
#include "kernels/knn_shared.cuh"

// Cube Generator Params
#define SIDE_LENGTH  10.0f
#define SIDE_DENSITY 100

// Query Params
// Intentionally high, to load the GPU like a real workload: many threads querying at once, competing for
// memory bandwidth and caches.
#define NUM_QUERIES  1000000
// How many of those queries (equally spaced) are checked against brute force, in a separate launch after measuring.
#define NUM_VALIDATED_QUERIES 1000
// Threads per block for LOCAL and GLOBAL; SHARED picks its own (see shared_threads_per_block).
#define THREADS_PER_BLOCK 256
// One unmeasured warm-up run, then NUM_REPETITIONS measured runs; the median is reported.
#define NUM_REPETITIONS 5

// K values of the sweep. K is a template parameter, so each value is a separate instantiation.
#define K_SWEEP 4, 16, 24, 48, 64, 128, 256, 512, 1024

enum MemoryStrategy { LOCAL, GLOBAL, SHARED, NUM_STRATEGIES };

static const char* strategy_name(MemoryStrategy s) {
    switch (s) {
        case LOCAL:        return "LOCAL";
        case GLOBAL:       return "GLOBAL";
        case SHARED:       return "SHARED";        // default 48 KB per block
        default:           return "UNKNOWN";
    }
}

static int g_exit_code = 0;

#define CUDA_CHECK(call)                                                                        \
    do {                                                                                        \
        const cudaError_t err_ = (call);                                                        \
        if (err_ != cudaSuccess) {                                                              \
            printf("  [CUDA ERROR] %s at %s:%d: %s\n", #call, __FILE__, __LINE__,              \
                   cudaGetErrorString(err_));                                                   \
            exit(2);                                                                            \
        }                                                                                       \
    } while (0)

// Mover adentro de generator (para que cada query sea si o si adentro de la nube generada)
static void generate_random_queries(float *out, int n, float length) {
    const float half = length / 2.0f;
    srand(42);
    for (int i = 0; i < n * 3; i++)
        out[i] = ((float)rand() / RAND_MAX) * length - half;
}

struct Scene {
    Point<3> *d_points;
    uint32_t  num_points;
    float    *d_queries;
    uint32_t *d_validation;
    int       shared_limit;         // bytes per block (default limit, no opt-in)
    int       max_threads_per_sm;
};

struct LaunchConfig {
    bool   fits;         // false: not even one warp fits in shared memory (SHARED)
    int    threads;      // threads per block
    size_t smem_bytes;   // dynamic shared memory per block
};

// Largest multiple of 32 (at most THREADS_PER_BLOCK) such that threads * K * 8 B fits in limit_bytes.
static LaunchConfig shared_launch_config(int k, int limit_bytes) {
    const int by_memory = limit_bytes / (k * (int)sizeof(uint64_t));
    const int threads = std::min(THREADS_PER_BLOCK, by_memory / 32 * 32);
    if (threads < 32) return {false, 0, 0};
    return {true, threads, (size_t)threads * k * sizeof(uint64_t)};
}

template<int K, bool VALIDATE>
static void launch(MemoryStrategy strategy, const LaunchConfig &cfg, const QueryLaunch &args, uint64_t *d_candidates) {
    const int blocks = (args.count + cfg.threads - 1) / cfg.threads;
    switch (strategy) {
        case LOCAL:
            knn_query_local<K, VALIDATE><<<blocks, cfg.threads>>>(args);
            break;
        case GLOBAL:
            knn_query_global<K, VALIDATE><<<blocks, cfg.threads>>>(args, d_candidates);
            break;
        case SHARED:
            knn_query_shared<K, VALIDATE><<<blocks, cfg.threads, cfg.smem_bytes>>>(args);
            break;
        default: break;
    }
}

// All NUM_QUERIES queries in one launch. This is what is measured.
template<int K>
static void run_all_queries(const Scene &s, MemoryStrategy strategy, const LaunchConfig &cfg, uint64_t *d_candidates) {
    launch<K, false>(strategy, cfg, {s.d_points, s.num_points, s.d_queries, NUM_QUERIES, 1, nullptr}, d_candidates);
}

template<typename Kernel>
static void kernel_resources(Kernel kernel, const LaunchConfig &cfg, int max_threads_per_sm,
                             int &regs, size_t &local_bytes, double &occupancy) {
    cudaFuncAttributes attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
    regs = attr.numRegs;
    local_bytes = attr.localSizeBytes;
    int blocks_per_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, cfg.threads, cfg.smem_bytes));
    occupancy = (double)(blocks_per_sm * cfg.threads) / max_threads_per_sm;
}

template<int K>
static void run_strategy(const Scene &s, MemoryStrategy strategy) {
    LaunchConfig cfg{true, THREADS_PER_BLOCK, 0};
    if (strategy == SHARED) cfg = shared_launch_config(K, s.shared_limit);

    printf("%-13s K=%-5d ", strategy_name(strategy), K);

    if (!cfg.fits) {
        printf("does not fit: %zu B per thread, not even one warp fits in the shared memory limit\n",
               K * sizeof(uint64_t));
        return;
    }

    // Resources of the measured kernel (VALIDATE=false).
    int regs = 0; size_t local_bytes = 0; double occupancy = 0;
    switch (strategy) {
        case LOCAL:  kernel_resources(knn_query_local<K, false>,  cfg, s.max_threads_per_sm, regs, local_bytes, occupancy); break;
        case GLOBAL: kernel_resources(knn_query_global<K, false>, cfg, s.max_threads_per_sm, regs, local_bytes, occupancy); break;
        default:     kernel_resources(knn_query_shared<K, false>, cfg, s.max_threads_per_sm, regs, local_bytes, occupancy); break;
    }

    // GLOBAL's buffer is reserved outside the measured window.
    uint64_t *d_candidates = nullptr;
    if (strategy == GLOBAL) {
        // Check free memory instead of relying on cudaMalloc: on Windows (WDDM) it succeeds past device memory and
        // pages to system RAM, which would measure PCIe instead of the strategy.
        const size_t bytes = sizeof(uint64_t) * (size_t)K * NUM_QUERIES;
        size_t free_bytes = 0, total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (bytes > free_bytes) {
            printf("does not fit: %zu MB of candidates, %zu MB free on the device\n", bytes >> 20, free_bytes >> 20);
            return;
        }
        CUDA_CHECK(cudaMalloc(&d_candidates, bytes));
    }

    // Warm-up (unmeasured).
    run_all_queries<K>(s, strategy, cfg, d_candidates);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    std::vector<float> times;
    for (int r = 0; r < NUM_REPETITIONS; r++) {
        CUDA_CHECK(cudaEventRecord(t0));
        run_all_queries<K>(s, strategy, cfg, d_candidates);
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        CUDA_CHECK(cudaGetLastError());
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        times.push_back(ms);
    }
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    std::sort(times.begin(), times.end());
    const float median_ms = times[times.size() / 2];

    // Validation: separate launch of the same strategy (VALIDATE=true) on equally spaced queries.
    CUDA_CHECK(cudaMemset(s.d_validation, 0, NUM_VALIDATION_COUNTERS * sizeof(uint32_t)));
    launch<K, true>(strategy, cfg, {s.d_points, s.num_points, s.d_queries, NUM_VALIDATED_QUERIES,
                                    NUM_QUERIES / NUM_VALIDATED_QUERIES, s.d_validation}, d_candidates);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    uint32_t h_val[NUM_VALIDATION_COUNTERS];
    CUDA_CHECK(cudaMemcpy(h_val, s.d_validation, sizeof(h_val), cudaMemcpyDeviceToHost));
    const uint32_t completed = h_val[THREADS_COMPLETED], passed = h_val[CHECKS_PASSED], failed = h_val[CHECKS_FAILED];
    const bool valid = failed == 0 && completed == NUM_VALIDATED_QUERIES && passed == NUM_VALIDATED_QUERIES;
    if (!valid) g_exit_code = 1;

    if (d_candidates) cudaFree(d_candidates);

    printf("thr=%-3d smem=%-6zu regs=%-3d local=%-5zu occ=%.3f | median %9.3f ms (min %9.3f, max %9.3f) "
           "%8.4f us/query | valid %u/%u%s\n",
           cfg.threads, cfg.smem_bytes, regs, local_bytes, occupancy,
           (double)median_ms, (double)times.front(), (double)times.back(),
           (double)median_ms * 1000.0 / NUM_QUERIES, passed, NUM_VALIDATED_QUERIES, valid ? "" : "  [FAIL]");
}

template<int K>
static void run_k(const Scene &s) {
    for (int st = 0; st < NUM_STRATEGIES; st++)
        run_strategy<K>(s, static_cast<MemoryStrategy>(st));
}

template<int... Ks>
static void run_sweep(const Scene &s) {
    (run_k<Ks>(s), ...);
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    CUDA_CHECK(cudaFree(nullptr)); // create the context outside the measured windows

    const size_t total_points = (size_t)SIDE_DENSITY * SIDE_DENSITY * SIDE_DENSITY;

    printf("=== KD-Tree Benchmark ===\n");
    printf("  GPU: %s (sm_%d%d, %d SMs, %d threads/SM, shared/block %zu B)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.maxThreadsPerMultiProcessor,
           prop.sharedMemPerBlock);
    printf("  Generator: CUBE   Side length: %.1f   Side density: %d   Points: %zu\n",
           (double)SIDE_LENGTH, SIDE_DENSITY, total_points);
    printf("  Queries: %d   Validated: %d   Repetitions: %d (+1 warm-up, median reported)\n",
           NUM_QUERIES, NUM_VALIDATED_QUERIES, NUM_REPETITIONS);
    printf("  LOCAL/GLOBAL: %d threads/block. SHARED: largest multiple of 32 <= %d with threads*K*8 B <= limit.\n\n",
           THREADS_PER_BLOCK, THREADS_PER_BLOCK);

    auto *h_points = new Point<3>[total_points];
    generate_cube_points(h_points, SIDE_DENSITY, SIDE_LENGTH);

    Scene s{};
    s.num_points = (uint32_t)total_points;
    s.shared_limit = (int)prop.sharedMemPerBlock;
    s.max_threads_per_sm = prop.maxThreadsPerMultiProcessor;

    CUDA_CHECK(cudaMalloc(&s.d_points, sizeof(Point<3>) * total_points));
    CUDA_CHECK(cudaMemcpy(s.d_points, h_points, sizeof(Point<3>) * total_points, cudaMemcpyHostToDevice));

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    build_kd_tree<Point<3>>(s.d_points, total_points);
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    CUDA_CHECK(cudaGetLastError());
    float build_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&build_ms, t0, t1));
    printf("  Build time: %.3f ms\n\n", (double)build_ms);

    auto *h_queries = new float[NUM_QUERIES * 3];
    generate_random_queries(h_queries, NUM_QUERIES, SIDE_LENGTH);
    CUDA_CHECK(cudaMalloc(&s.d_queries, sizeof(float) * NUM_QUERIES * 3));
    CUDA_CHECK(cudaMemcpy(s.d_queries, h_queries, sizeof(float) * NUM_QUERIES * 3, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&s.d_validation, NUM_VALIDATION_COUNTERS * sizeof(uint32_t)));

    run_sweep<K_SWEEP>(s);

    cudaFree(s.d_points);
    cudaFree(s.d_queries);
    cudaFree(s.d_validation);
    delete[] h_points;
    delete[] h_queries;

    printf("\n=== Benchmark Complete: %s ===\n", g_exit_code == 0 ? "all validations passed" : "FAILURES");
    return g_exit_code;
}
