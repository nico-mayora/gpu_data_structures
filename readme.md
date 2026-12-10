# PhotonTree — exact K-nearest-neighbour queries on the GPU

**PhotonTree** is a small, header-only CUDA library that builds a kd-tree and answers
**exact K-nearest-neighbour (KNN)** queries entirely on the GPU. It is meant to be called from
device code, millions of times per frame.

To test it on a real workload, and to serve as a usage example, the repo also contains a **GPU photon mapper** built on
OptiX + [OWL](https://github.com/owl-project/owl), which uses PhotonTree for every photon lookup.

> Final project for the Computer Engineering degree at FIng (Universidad de la República), 2025.
> *"Uso eficiente de GPU en estructuras jerárquicas de datos espaciales"*, by Franco Olivera and Nicolás Mayora Roth.

---

## Why?

Photon mapping stores light as millions of points ("photons") and, for every pixel, asks
*"which K photons are closest to this point?"*. A single frame can need 10⁸–10⁹ of those queries
over up to 10⁷ photons, so brute force (`O(N·Q)`) is out of the question. Most of the
frame time goes to the photon search, not to the ray tracing.

GPUs have RT cores for ray tracing, but nothing that speeds up KNN, so the search structure
has to be written by hand and tuned to the hardware. PhotonTree aims to be:

- **Exact**: returns the true K nearest points, not approximate ones.
- **Callable from device code**: any CUDA kernel or OptiX program can run a query directly.
- **Free of allocations**: the caller supplies the candidate buffer.
- **Predictable**: `K` is a compile-time constant, so memory and register use are fixed.
- **Generic**: works with any point type that meets a tiny interface.
- **Readable**: the whole library is about 340 lines across 4 headers.

## How it works

| Piece | Idea |
|---|---|
| **Implicit layout** | The tree is a *complete* binary tree stored level by level in a flat array. The children of `i` are `2i+1` and `2i+2`. There are no pointers and no per-node metadata, and each node is exactly one point. |
| **In-place build** | `build_kd_tree` reorders your device array into tree order using Wald's level-by-level tag-based construction. The tree *is* your array, permuted. |
| **Cyclic split axis** | Split dimension cycles across levels: level `l` splits on dimension `l mod d`; the split axis comes from the index and is never stored. |
| **Stack-free traversal** | The traversal uses parent/child index arithmetic, so it needs no stack and no recursion. That leaves per-thread memory free for the candidate list. |
| **Packed candidates** | Each candidate is one `uint64_t`: the distance in the high 32 bits and the index in the low 32. A single integer comparison orders candidates by distance. |
| **Swappable candidate lists** | `FixedQueryResult<K>` keeps a sorted array and `HeapQueryResult<K>` keeps a max-heap. The buffer can live in local, global or shared memory, whichever the caller picks. You can even bring your own. |

## Using the library

The library lives in [`kd-tree-samples/common/kdtree/`](kd-tree-samples/common/kdtree):

| Header | Contents |
|---|---|
| `builder.cuh` | `build_kd_tree(P* d_points, size_t N)`: host function that builds the tree **in place** |
| `queries.cuh` | `knn`, `fcp` (K = 1) and `get_closest_k_points_in_range`, plus the result types |
| `data.cuh` | `Point<DIM>`, a reference point type |
| `constants.cuh` | Shared constants |

### 1. Define a point type

Any type with `coords`, `dist2` and `dimension` works. Other fields come along as payload:

```cpp
struct Photon {
    static constexpr int dimension = 3; // required
    float coords[dimension];            // required
    float3 power, direction;            // payload: ignored by the tree, moved during the build

    __device__ float dist2(const float *x) const {   // required: squared distance
        float a = 0.f;
        for (int i = 0; i < 3; ++i) { float d = coords[i] - x[i]; a += d * d; }
        return a;
    }

};
```

### 2. Build (host side)

```cpp
#include "common/kdtree/builder.cuh"

Photon *d_photons;                       // already on the device
build_kd_tree<Photon>(d_photons, N);     // reorders d_photons in place
```

### 3. Query (device side)

```cpp
#include "common/kdtree/queries.cuh"

template<int K>
__global__ void gather(const Photon *tree, uint32_t N, const float3 *queries, int Q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Q) return;

    float q[3] = { queries[i].x, queries[i].y, queries[i].z };

    uint64_t buf[K];                         // you choose the memory: local, global or shared
    HeapQueryResult<K> result(buf);          // or FixedQueryResult<K> (sorted)
    knn<Photon, HeapQueryResult<K>>(q, tree, N, &result);
    // get_closest_k_points_in_range(q, tree, N, maxDist2, &result) limits the search radius

    result.forEach([&](uint32_t idx, float dist2) {
        const Photon &p = tree[idx];         // indices point into the (reordered) tree array
        // ... accumulate ...
    });
}
```

The three kernels in [`benchmark/kernels/`](kd-tree-samples/benchmark/kernels) are complete examples,
one for each memory strategy.

## Repository layout

```
kd-tree-samples/
├── common/kdtree/     ← the PhotonTree library
├── common/data/       scene loaders (Mitsuba 3 XML, OBJ, textures) and the .kdt photon-map file format
├── photon-mapper/     photonEmitter: pass 1, traces photons and writes global and caustic maps
├── ray-tracer/        pathTracer: pass 2, renders with final gather and caustic gather
├── benchmark/         kdtree_benchmark: synthetic KNN benchmark with brute-force validation
├── scenes/            cornell-box, sponza, water-caustic, kitchen (Mitsuba 3 format)
└── mitsuba/           reference renders and tone-mapping script for visual comparison
```

## Building

**Requirements**
- NVIDIA GPU and CUDA Toolkit 12.x
- CMake ≥ 3.27, and a C++20 compiler (Visual Studio 2022 on Windows)
- OptiX SDK 8.0, with the `OptiX_INSTALL_DIR` environment variable pointing at it

```bash
git clone --recursive git@github.com:nico-mayora/photon-tree.git
cd photon-tree/kd-tree-samples
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

This produces `photonEmitter`, `pathTracer` and its K variants (`pathTracer_kglobal_*`,
`pathTracer_kcaustic_*`), and `kdtree_benchmark`. On Windows, put `owl.dll` next to the
executables (or on your `PATH`).

## Running

Run the programs from the `kd-tree-samples/` folder. Photon maps are read from and written to `photon_maps/`.

**1. Generate photon maps**

```bash
photonEmitter <scene> <global_photons> <caustic_photons>
photonEmitter cornell-box 1000000 100000
# -> photon_maps/cornell-box_normal_1000000.kdt, photon_maps/cornell-box_caustic_100000.kdt
```

**2. Render**

```bash
pathTracer <scene> <global_photons> <caustic_photons> [benchmark] [visible]
pathTracer cornell-box 1000000 100000              # interactive viewer with an ImGui HUD
pathTracer cornell-box 1000000 100000 benchmark    # headless; prints the average frame time
```

If you leave out the photon counts, the values from the scene file are used.
`K` is fixed at compile time (default: 32 global, 128 caustic). For other values, use the
`pathTracer_kglobal_<K>` / `pathTracer_kcaustic_<K>` builds, or set
`K_GLOBAL_PHOTONS` / `K_CAUSTIC_PHOTONS`.

**3. Benchmark**

```bash
kdtree_benchmark                                   # synthetic: 1M points, 1M queries, K = 4 … 1024
run_benchmark.bat cornell-box 1000000 100000       # photon mapper: sweeps all K variants and writes a results table
```

See [`TEST_INSTRUCTIONS.md`](kd-tree-samples/TEST_INSTRUCTIONS.md) for the full benchmarking workflow.

## Limitations

- The tree is static: there are no insertions or deletions after the build.
- Queries are exact and meant for low-dimensional points (the app uses 3D).
- The photon mapper is a demo, not a production renderer

## License

[MIT](LICENSE) © 2026 Nicolás Mayora, Franco Olivera

## Gallery

Scenes rendered with the photon mapper. Render times for these runs was capped at 5 minutes.

**Bathroom**

![Bathroom](imgs/bathroom.png)

**Bathroom 2**

![Bathroom 2](imgs/bathroom2.png)

**Glass of water**

![Glass of water](imgs/glass-of-water.png)

**Kitchen**

![Kitchen](imgs/kitchen.png)

**Veach bidir**

![Veach bidir](imgs/veach-bidir.png)
