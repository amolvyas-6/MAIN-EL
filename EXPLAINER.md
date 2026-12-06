# NeRF2Mesh-GPU | From photos to a 3D scene

**Classroom guide for Parallel Architecture and GPU Programming (PAGP, CS372IA) and Computer Graphics and Virtual Reality (CGVR) at RV College of Engineering.**

Imagine photographing a toy fox from several overlapping angles. NeRF2Mesh-GPU learns a 3D representation from those photos and gives you two results. A **NeRF view** is an image rendered from a chosen camera, potentially one you never used during capture. A **GLB mesh** is an explicit 3D surface made of triangles that you can orbit, inspect in wireframe, and download.

> **Opening explanation.** “We built on Instant-NGP. It already learns scenes from photos and uses an occupancy grid to avoid evaluating the network in empty space. We use that grid to do two more things. An exact GPU distance transform lets a ray jump farther between occupied regions. Sparse marching cubes lets us extract the surface without evaluating density across the entire mesh grid. We put both into a photo-to-mesh service and measured the correctness and cost of each change.”

## 1. One capture, two outputs

```text
Overlapping photos of the toy fox
        ↓
FastAPI upload → FIFO or shortest-job-first queue → one worker
        ↓
COLMAP finds camera parameters and poses → transforms.json
        ↓
Headless Instant-NGP learns the scene → scene.ingp and occupancy data
        ├─ Camera rays + exact distance field → NeRF preview images
        └─ Density samples + sparse marching cubes → mesh.glb
        ↓
NeRF2Mesh Studio shows rendered viewpoints, the interactive mesh,
queue status, GPU telemetry, and recorded benchmark results
```

The two output paths start from the **same trained field**. The rendering branch turns the field into pixels for one camera. The mesh branch turns a level of the field into a surface for any mesh-viewer camera. Distance-guided rendering reads an EDT derived from packed occupancy bits. Sparse extraction uses the existing float extraction mask and can run independently of the EDT. [Implementation overview](../IMPLEMENTATION_README.md) · [Capture worker](../service/capture.py)

The project contribution is the implementation and comparison inside one Instant-NGP checkout. Original NeRF introduced the learned volumetric representation. Instant-NGP supplied the hash-grid model and baseline renderer. NGP-RT motivated occupancy-distance traversal. Felzenszwalb and Huttenlocher supplied the exact transform, Rong and Tan supplied jump flooding, and Lorensen and Cline supplied marching cubes. Dyken et al. motivated parallel compaction with HistoPyramids, while this implementation uses exclusive scans. Tang et al.'s textured mesh recovery uses adaptive refinement. Studio exports an indexed, vertex-colored isosurface. [NeRF](https://arxiv.org/abs/2003.08934) · [Instant-NGP](https://arxiv.org/abs/2201.05989) · [NGP-RT](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03255.pdf) · [HistoPyramids](https://doi.org/10.1111/j.1467-8659.2008.01182.x) · [Adaptive mesh refinement](https://arxiv.org/abs/2303.02091)

## 2. CGVR | How photos become a renderable field

### Camera geometry and COLMAP

Suppose the fox's ear tip appears in three photographs. It lands at different pixel coordinates because each photograph has a different viewpoint. **Intrinsics** describe how the camera maps a direction to a pixel, including focal length, principal point and lens distortion. **Extrinsics** describe the camera's rotation and translation relative to the scene. Together they let the renderer back-project a pixel to a ray in 3D.

Studio uses **structure from motion** through PyCOLMAP. It extracts local features on the CPU, matches features across all pairs of photos on the CPU, and runs incremental mapping. In incremental reconstruction, geometric checks filter inconsistent matches, observations from distinct views triangulate sparse 3D points, and more cameras are registered against the reconstruction. **Bundle adjustment** refines the poses, points and relevant camera parameters by minimizing reprojection error, the difference between observed feature pixels and the projections of the estimated 3D points. Studio picks the reconstruction with the most registered photos and requires at least three. Its conversion script inverts COLMAP's world-to-camera transforms to camera-to-world, adjusts the coordinate convention, aligns and recenters the scene, and normalizes camera positions. It writes filenames, intrinsics and pose matrices to `transforms.json`. The scale of this monocular reconstruction is relative to the capture. [COLMAP paper](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html) · [Pose conversion](../scripts/colmap2nerf.py) · [Capture worker](../service/capture.py)

For the fox, COLMAP's sparse ear, eye and base points establish where the cameras were. Instant-NGP uses the **photos and recovered cameras** to learn the field that will provide the final fox geometry. Sharp, overlapping photos with distinct viewpoints help pose recovery. A moving subject, changing lighting, blur or a largely featureless object makes consistent matching and training harder. [Capture guidance](nerf_dataset_tips.md)

### Instant-NGP training

A **Neural Radiance Field** assigns volume density to a 3D position and predicts radiance, represented as RGB, for a position viewed from a direction. Density controls how much light is absorbed along a short segment. Direction-dependent color helps represent effects such as a highlight that moves as the camera moves.

Instant-NGP encodes a position at multiple grid resolutions. At each level it looks up learned features at nearby grid corners, using hashing to keep storage bounded at fine levels, and trilinearly interpolates the features at the query position. Coarse levels can encode the overall fox shape and fine levels can encode smaller details. A compact neural network uses those features to predict density and provides features to a color network that also receives an encoded viewing direction. During training, it renders rays through sampled photo pixels, compares the rendered colors with the input colors, and backpropagates the error to update the network and the grid features. The saved `.ingp` snapshot lets the worker reload the trained scene for previews and mesh extraction. [Instant-NGP paper](https://arxiv.org/abs/2201.05989) · [NeRF configuration](../configs/nerf/base.json) · [Headless runner](../scripts/run.py)

### A single pixel by volume rendering

1. Place the virtual camera using its pose. Back-project the pixel using its intrinsics to get a ray `r(t) = origin + t × direction`. Intersect the ray with the scene's render bounds.
2. March front to back along the ray. Near samples can be spaced close together and spacing can increase with depth through cone stepping. An occupancy query identifies where the network needs to be evaluated.
3. At sample `i`, turn density `σᵢ` over step length `Δᵢ` into opacity `αᵢ = 1 − exp(−σᵢΔᵢ)`. The incoming **transmittance** `Tᵢ` is the fraction of light still available, given by the product of `(1 − α)` over earlier samples. Add `Tᵢ αᵢ cᵢ` to the pixel color, where `cᵢ` is the predicted RGB. The renderer stops at the scene limit or when the ray has accumulated enough opacity. Remaining transmittance can contribute background color.

For example, if empty air contributes zero opacity, orange fur with opacity 0.8 contributes 80% of its color and leaves 20% transmittance. If the next surface is fully opaque, it contributes the remaining 20%. Move the virtual camera and the same field can render a different set of rays. This is **novel-view synthesis**. [NeRF paper](https://arxiv.org/abs/2003.08934) · [Fused renderer](../include/neural-graphics-primitives/fused_kernels/render_nerf.cuh)

### The occupancy accelerator shared by both courses

The learned field and the occupancy grid store different information. The field gives a value at a queried position. The grid summarizes where density may matter so the system can spend fewer network queries. Each **cascade** has a `128 × 128 × 128` voxel grid. Higher cascades cover cubes of increasing size around the same center, so voxel width doubles each level. The checkout supports up to eight cascades and uses the active levels for the scene.

Instant-NGP evaluates density at sampled locations, updates per-voxel estimates, and thresholds them into the renderer's **packed bitfield**, storing eight flags per byte. Coarser levels also receive occupancy pooled from finer levels. Morton order interleaves coordinate bits to store spatially nearby voxels near each other. The EDT kernels read these packed flags and work in row-major order within each cascade. Mesh extraction uses the underlying float grid with the threshold used by the dense extraction mask. The learned field, its occupancy bitfield, the distance to occupied voxel centers, and the final surface are four distinct pieces of data. [Grid constants and lookup](../include/neural-graphics-primitives/nerf_device.cuh) · [Occupancy updates and extraction](../src/testbed_nerf.cu)

## 3. PAGP | Exact EDT and jump flooding

A **Euclidean distance transform (EDT)** assigns each voxel the straight-line distance from its center to the nearest occupied voxel's center. An occupied voxel is a **seed** and has distance zero. An empty cascade has infinite distances. For example, a nearest seed three cells across and four cells up has squared distance `3² + 4² = 25`, or distance five voxel widths. The stored distance is unsigned and tied to occupancy cells. The renderer converts it to a clearance estimate before using it.

### Exact separable EDT

1. Initialize a voxel cost of 0 at seeds and infinity elsewhere. The CUDA initialization kernel reads one voxel per thread and unpacks Morton-indexed occupancy into row-major work buffers.
2. Along a line of voxels, for output position `x`, compute the smallest value of `f(q) + (x − q)²` over candidate sites `q`. Here `f(q)` is the input cost at the candidate. Each candidate gives a parabola. The lowest parabola at each position forms the **lower envelope**. A forward sweep stores the candidate sites and the first integer position at which each wins. If a new parabola starts winning before the previous candidate's winning interval starts, that previous candidate can be popped. A second sweep uses the saved breakpoints to write the line's output. For a line with seeds at indices 0 and 4, the initial costs `[0, ∞, ∞, ∞, 0]` become `[0, 1, 4, 1, 0]`.
3. Run the transform in X, then Y, then Z. The X pass finds the best squared X cost. The Y pass adds squared Y cost and minimizes again, and the Z pass does the same. Because squared Euclidean distance is the sum of the three squared coordinate differences, this gives the same minimum as checking all seeds in 3D. Take a square root per voxel at the end.

**GPU mapping.** Each pass launches one thread per line, with `N²` independent lines per cascade of side `N`. The line sweep itself is sequential within its thread. Threads in a block use interleaved regions of shared memory for their private candidate and breakpoint arrays, so neighboring threads can use different memory banks. Axis passes reuse two global scratch buffers and run in order on a CUDA stream, because each pass reads the previous pass's result. Each candidate enters and leaves the envelope at most once, so a line takes O(N) work and a cascade takes O(N³) work overall. The headless tests compare against CPU brute force on small grids and an analytic answer at full grid size. [Exact EDT paper](https://theoryofcomputing.org/articles/v008a019/) · [CUDA distance transforms](../src/distance_transform.cu) · [Reference tests](../tests/distance_transform.py)

### Jump flooding algorithm (JFA)

JFA starts by labeling each occupied voxel with its own seed index and every other voxel with an invalid index. One GPU thread per voxel then looks at the previous pass's candidates in a strided `3 × 3 × 3` neighborhood, including itself. It compares squared distances to the **seeds represented by those candidates** and writes the closest one seen to a second buffer. Swap the buffers and halve the stride. On an eight-voxel-wide toy grid the strides are 4, 2 and 1. A voxel four cells from the ear can discover its seed on the first pass and then relay it on finer passes. For a `128³` grid the strides are 64, 32, 16, 8, 4, 2 and 1. A final pass converts seed indices into distances.

JFA exposes one thread per voxel per pass and uses O(N³ log N) total work per cascade. A voxel can only choose from the seeds that reach it. If the true nearest seed is missing, the reported distance is too large. Imagine the ear is five cells from the ray, but only a seed from the farther tail reaches the query. Trusting that longer clearance could skip the ear. The project times and checks JFA as a comparison and uses the **exact EDT for rendering**. [Jump flooding paper](https://www.comp.nus.edu.sg/~tants/jfa/i3d06.pdf) · [CUDA implementation](../src/distance_transform.cu)

### How a ray takes a safe jump

Original Instant-NGP already skips empty cells. It checks occupancy, uses a coarser empty voxel where available, and advances to the next sample at or beyond that voxel's exit. The distance-guided path begins with the same occupancy check and can cross several empty voxels in one iteration.

- For cascade `m`, the width of one voxel is `s = 2ᵐ / 128` in scene units. The EDT value `D` is in voxel widths, so the center-to-center distance is `D × s`.
- The actual ray point can be half a voxel diagonal from its voxel center. Occupied space can also extend half a diagonal from the closest seed center toward the ray. Subtract both radii. The clearance bound is `(D − √3) × s`. For `D = 5`, the bound is about `3.27 × s` before further clipping.
- Clip the jump at a boundary where the occupancy lookup cascade can change and leave a small margin for floating-point rounding. A long jump in one cascade may otherwise bypass a region described by another cascade. Use the normal voxel advance whenever the bound cannot give a longer valid jump.
- Keep a fixed phase in **stepping space**, where successive sample indices are one unit apart even when steps in scene space grow with depth. Choose a whole sample index inside the proven empty interval and then check occupancy again. In a simplified equal-spacing example, if the margin allows movement up to `3.27 × s` and samples are one `s` apart, the ray can land at the third sample. Preserving this phase keeps the occupied samples aligned with the fixed-lattice voxel control and avoids drift from repeatedly converting the current distance to stepping space.

The exact field is cached per render device and rebuilt on the next accelerated shaded render after occupancy changes. The render benchmark times the cached case. Both renderers call the same stepping helper. The **fused** renderer assigns one pixel ray to each thread and keeps traversal, network evaluation, and compositing inside one CUDA kernel. The **unfused** renderer launches ray-input generation, batched inference, compositing and live-ray compaction separately. Rays cover different distances and hit different amounts of material, so threads in a warp can have different work. Skipping saves loop iterations, while field reads, cascade and margin checks, memory traffic and warp divergence all still affect elapsed time. [Safe-stepping helper](../include/neural-graphics-primitives/nerf_device.cuh) · [Renderer and cache](../src/testbed_nerf.cu)

## 4. CGVR and PAGP | Turn density into a triangle mesh

An **isosurface** connects positions where a scalar field equals a chosen threshold. Imagine cutting across the fox's cheek with a cube. If one corner is inside the density surface and the other seven are outside, the three edges touching that corner cross the surface. Find a vertex on each crossing edge and join the three vertices to approximate that small patch.

**Marching cubes** classifies each cell with the eight corner comparisons `sample > iso`. These bits give one of 256 cases. The case table specifies which of the cube's 12 edges contain the vertices of each triangle. A cell can emit zero to five triangles. For an edge from `a` to `b` with values `fₐ` and `fᵦ`, the crossing is `a + u × (b − a)` where `u = (iso − fₐ) / (fᵦ − fₐ)`. If the values are 1 and 4 and the threshold is 2.5, the crossing is halfway along the edge. Here the extractor uses the raw network density output with the existing extraction mask. The render opacity formula uses activated density. The threshold affects the shape and detail that appears. [Marching cubes reference](https://doi.org/10.1145/37402.37422) · [Density sampling and threshold](../src/testbed_nerf.cu) · [Triangle table](../src/marching_cubes_table.inl)

### Dense baseline

For a grid of `N³` samples, there are `(N − 1)³` cells. Dense Instant-NGP evaluates the density network at every requested lattice point in batches, then applies its occupancy-derived mask. It tracks positive X, Y and Z edges using an integer workspace over the full grid. The vertex and face kernels first run to count output using atomics, then run again to emit vertices and triangle indices into the allocated buffers. Normals and vertex colors are computed afterward. At `1024³`, a float per sample alone takes 4 GiB, about 4.3 decimal GB, before allocating positions, edge workspaces or mesh output. [Dense extraction and postprocessing](../src/testbed_nerf.cu) · [Dense GPU extraction](../src/marching_cubes.cu)

### Sparse pipeline from capture to geometry

The sparse extractor preserves the dense path's bounding box, lattice, raw density convention, mask, and triangle cases. A tile groups cells in the **extraction grid**. A CUDA thread block groups threads for work on the GPU. One does geometric partitioning and the other is an execution unit.

| Stage | What the algorithm does | Where the parallelism comes from |
| --- | --- | --- |
| Find candidate tiles | Partition cells into tiles of 8³ or 16³ cells. A tile with side `B` needs a `(B + 1)³` sample lattice. The extra layer, or **halo**, gives boundary cells their far-side corners and aligns shared tile faces. Test a conservative occupancy footprint covering the tile and halo in every potentially contributing cascade. A tile with no contributing float-grid cell would be masked below the isovalue everywhere by the dense path and can be culled. | One thread checks each tile. Scan the keep flags and scatter the survivors into a compact candidate list. The footprint can keep extra tiles safely. |
| Evaluate density | Query the learned field in bounded batches at candidate sample positions. Apply the same per-sample mask as dense extraction. Clip padded border samples to the lattice and ignore cells beyond its boundary. | Threads generate sample positions and the network batches inference on the GPU. Candidate densities remain in GPU memory. |
| Find tiles with a possible surface | Each sample votes above or at/below the isovalue. Keep tiles with both votes. If all samples have the same sign, every cube in the tile produces zero triangles. | A CUDA block processes a candidate tile. Its threads OR the two sign flags in a shared-memory reduction. A scan and scatter produce the compact surface-tile list. |
| Classify cells and edges | Form the cell's eight-bit case and read the constant-memory triangle table. Count the indices to write. In a separate pass, count each sample's crossings on its three positive edges. | One thread per retained cell and one thread per retained tile sample for edge work. Independent exclusive scans assign disjoint offsets for face indices and for vertices. |
| Emit geometry | Interpolate the positions of crossing-edge vertices. Write the three indices for every triangle using the case table and the preassigned edge offsets. | Edges and cells write to their own scanned ranges. Neighboring cells share an indexed edge vertex within the tile, and emission needs no atomic counter to claim slots. |

Think of three fox tiles containing air, a piece of cheek, and a region well inside the shape. The air tile can disappear in the first pass. The cheek survives both tests and emits triangles. The interior tile can survive occupancy culling and then disappear when all sampled corners lie on the same side of the threshold. This explains why occupancy is a cheap first test and density signs are a finer second test. [Sparse CUDA kernels and scans](../src/sparse_marching_cubes.cu)

### Exclusive scan, with numbers

Suppose four cheek cells produce **[0, 2, 1, 3] triangles**. Their counts in units of triangle indices are **[0, 6, 3, 9]**. An exclusive prefix sum means “sum all earlier counts,” so the starting offsets are **[0, 0, 6, 9]**, with a final total of **18 indices**. The first cell writes nothing, the second writes indices 0–5, the third writes 6–8, and the fourth writes 9–17. The same pattern compacts keep flags `[0, 1, 0, 1]` into tile IDs `[1, 3]`. The scan determines the exact output size and addresses before emission. Thrust runs the scan on the GPU. Partial sums across groups of threads enable parallel work, and the host reads the total to allocate the next buffers. [Sparse scan implementation](../src/sparse_marching_cubes.cu)

### From GPU triangles to shaded GLB

The extractor computes mesh normals and queries colors at vertices. A NeRF can have different colors for different viewing directions, so the exporter samples one outward direction per vertex and stores a fixed vertex color. The Python GLB writer removes unused vertices, welds coincident positions across tile boundaries, and recomputes smooth **area-weighted vertex normals**. For each triangle, a cross product gives a perpendicular vector whose magnitude is proportional to triangle area. Sum those vectors at each incident vertex, then normalize the sum. The file stores positions, normals, vertex colors, and indexed triangles in binary glTF, with metadata that tells the viewer how to interpret those buffers.

Three.js loads the GLB through `GLTFLoader`, centers and scales it for display, and uses a perspective camera, WebGL and scene lights to shade the triangles. Orbit and zoom change that camera interactively. Wireframe exposes the tessellation. The NeRF tab switches between **pre-rendered PNGs**. For current captures, the worker picks nearby recovered camera pairs, averages their positions and uses spherical interpolation (SLERP) for their rotations, then renders up to six midpoint views from the field. The interactive graphics demonstration is the browser mesh viewer. Headset tracking and stereoscopic VR rendering were outside the implementation. [Mesh export](../scripts/mesh_glb.py) · [Preview generation](../service/capture.py) · [Three.js viewer](../service/web/app/mesh-view.jsx)

## 5. PAGP | What the GPU is doing across the pipeline

CUDA launches many threads, grouped into blocks. Blocks execute on streaming multiprocessors, and NVIDIA hardware schedules threads in **warps** of 32. A warp runs most efficiently when its lanes follow similar paths. Different ray lengths and different numbers of candidate voxels can cause lanes to diverge and leave some lanes waiting. The exact EDT uses many independent lines with sequential work inside each line. JFA has more fine-grained work per pass but also repeats neighborhood reads over multiple passes. These are different ways to expose parallelism on the same input.

The memory choices follow the algorithms. Global memory stores large voxel and mesh arrays. Shared memory holds short-lived EDT envelopes and lets a block cooperate on the tile reduction. Constant memory stores the read-only marching-cubes case table. Ordered kernel launches carry data from one pass to the next. Scans trade intermediate arrays and pass overhead for predictable allocation and independent writes. Mesh extraction gains most when culling avoids many network queries and full-volume buffers. Halo overlap, retained density, classification buffers and the final mesh still cost memory. [GPU kernels](../src/distance_transform.cu) · [Sparse GPU extraction](../src/sparse_marching_cubes.cu)

**Two meanings of occupancy come up in class.** NeRF occupancy means marked voxels in a scene. CUDA occupancy concerns how many warps are resident on a GPU multiprocessor compared with its hardware limit. NVML GPU utilization is a sampled device activity measurement. CUDA occupancy, memory throughput, and achieved bandwidth were not measured with Nsight for the reported results. [Project profiling scope](../rp.tex)

## 6. Service | From a submission to a browser preview

1. The Next.js Studio form uploads photos to FastAPI. It accepts 3–120 JPEG, PNG or WebP files. The API validates size and format, fixes orientation, converts to RGB, resizes the long edge to at most 1920 pixels, and saves normalized JPEG files. A job has a requested training step count and a mesh grid setting of 128³, 256³, or 512³.
2. The scheduler records metadata on disk and picks a waiting job. The job progresses through `queued → poses → training → exporting → complete`. An unsuccessful stage records a failure and keeps the worker log. One worker carries a job through pose recovery, headless training and export before starting another. Training saves the snapshot. Export reloads it, extracts a sparse mesh with tile size 8 and isovalue 2.5, then renders previews using distance-guided traversal. Subprocesses isolate the tools and release their CUDA allocations when they exit.
3. The browser polls status and telemetry while the work proceeds. NVML samples whole-device GPU utilization, VRAM and supported power readings once per second. The completed job exposes the GLB and preview images. The Measurements screen takes its summaries from recorded CSVs through the API. [FastAPI routes](../service/main.py) · [Queue and worker](../service/scheduler.py) · [Capture stages](../service/capture.py) · [Studio frontend](../service/web/app/page.jsx)

### FIFO and shortest-job-first

- **FIFO**, first in, first out, takes the earliest submitted waiting job.
- **SJF**, shortest job first, takes the job with the smallest estimated workload, breaking ties by submission time and ID. The implemented score adds total normalized megapixels, `n(n − 1)/2` potential pairs for `n` photos, `training steps / 100`, and `(mesh grid side / 128)³`. These terms approximate feature-processing, matching, training and meshing effort. The score is a ranking heuristic.
- Both policies are **non-preemptive**. A newly submitted short job waits for the running job. Concurrent submissions share a queue for one GPU worker. The worker runs one capture end-to-end at a time, including its CPU stages.

For an illustrative queue, suppose a large fox capture needs 6 minutes and a small one needs 2. If both are ready when the worker starts, running the large one first yields completion times of 6 and 8 minutes, or a mean of 7. Running the small one first yields completion times of 2 and 8 minutes, or a mean of 5. The batch still lasts 8 minutes in this idealized example, and the large capture waits longer in the second order. In the real system, service times vary and the estimates can be wrong. Long jobs can also wait through a stream of smaller arrivals. [Actual policy implementation](../service/scheduler.py) · [Scheduling experiment](../bench/scheduling.py)

## 7. What we measured and what to say about it

The main figures below come from the CSVs currently tracked in `results/` and match the Phase 2 deck and project paper. The earlier results write-up quotes other runs. The evaluation used an RTX 3070 Ti Laptop GPU with 8 GB VRAM. Paired methods used the same trained scene and settings. The GPU tables use medians of ten CUDA-event timings after three warm-up runs. Frame timings use a fixed view, warmed EDT cache and disabled step counters. Mesh memory figures are **device-wide sampled peaks**, taken through NVML every 10 ms. GPU extraction timing includes normals and vertex colors and ends before GLB serialization. [Environment](ENVIRONMENT.md) · [GPU benchmark harness](../bench/compare.py) · [Project paper](../rp.tex) · [Earlier results write-up](RESULTS.md)

### Distance field and rendering

The exact EDT matched its reference on all **eight fixtures**, covering empty, full, one-voxel, random, and full-resolution single-seed cases. On the 128³ single-seed fixture the exact EDT took **0.819 ms** and JFA **2.246 ms**. JFA found all the right distances in that fixture. In the random 24³ fixture JFA overestimated **13 voxels**, with a largest error of **0.764 voxel**. The timing is for this fixture, so it has a different scope from the cost of preparing all active cascades for a scene. [Raw EDT data](../results/distance_transform.csv) · [Reference fixtures](../tests/distance_transform.py)

The render benchmark distinguishes four paths. **No skip** tests occupancy at every sample position through empty space and still uses occupancy to gate inference. **Original Instant-NGP** uses its existing cell-boundary skips and repeatedly converts the current position to stepping space. **Fixed-lattice voxel skipping** uses voxel-boundary skips with a stable stepping phase. **Exact skip** uses that same stable scheme plus longer safe jumps from the cached field. The fixed-lattice voxel path is the direct image regression control. The sample-by-sample path measures the effect of skipping empty positions.

| 800 × 600 on external power | No skip, ms/frame | Exact skip, ms/frame | Empty advances per pixel ray, no skip → exact |
| --- | ---: | ---: | ---: |
| Fox, fused | 37.05 | 38.76 | 670.86 → 33.89 |
| Fox, unfused | 68.72 | 59.40 | 672.06 → 34.42 |
| Spheres, fused | 52.12 | 48.03 | 121.04 → 26.68 |

The step metric counts **empty-space advance iterations**, averaged across all pixel rays per view and summarized by the median across views. It includes zero counts for rays that miss the volume. Total samples and total network evaluations are different metrics. Empty advance counts fell across the board. Frame time fell in unfused Fox and fused Spheres against no skip, and rose in fused Fox. The separate earlier comparison against **original Instant-NGP** showed fused Fox moving from 36.37 to 37.27 ms, unfused Fox from 56.97 to 55.99 ms, and fused Spheres from 41.25 to 41.48 ms. The speed claim depends on the control, workload and renderer. [Fox fused CSV](../results/render_fox_fused_no_skip.csv) · [Fox unfused CSV](../results/render_fox_unfused_no_skip.csv) · [Spheres CSV](../results/render_spheres_fused_no_skip.csv) · [Archived original-renderer comparisons](https://github.com/amolvyas-6/MAIN-EL/tree/797c94fa4155f2f3de9b61e17dfc95b37a22db4e/results)

**Image quality.** PSNR measures pixel error on a decibel scale, with higher values indicating closer images. Identical images have zero mean squared error and infinite PSNR. SSIM compares local luminance, contrast and structure, with 1 for identical images. Exact skipping matched **fixed-lattice voxel skipping pixel for pixel** across the tested views. Against no skip, median RGB PSNR exceeded 88 dB in all three configurations, while the largest normalized RGBA difference reached 0.0651 on Fox. Against the independent ground-truth images in Spheres, both timed modes had median PSNR **19.00 dB** and SSIM **0.6608** at the shown precision. Fox's referenced photos in these runs were training views. Renderer-to-renderer agreement tests the change to traversal. Held-out image quality tests the learned scene's rendering from unseen cameras. [Fox quality rows](../results/render_fox_fused_no_skip.csv) · [Spheres held-out quality rows](../results/render_spheres_fused_no_skip.csv) · [Quality checks](../bench/compare.py)

### Dense versus sparse marching cubes

Fox pairs used the same saved scene, bounding box, isovalue of 2.5 and lattice at each resolution. The sparse runs used tiles of 8³ cells. OOM means the GPU allocation failed.

| Grid samples | Dense ms | Sparse ms | Dense peak VRAM, MiB | Sparse peak VRAM, MiB | Paired geometry |
| --- | ---: | ---: | ---: | ---: | --- |
| 256³ | 58.16 | 57.69 | 1,602 | 1,200 | 5,436,283 triangles each, sampled Chamfer 0 |
| 512³ | 307.42 | 242.06 | 5,554 | 2,548 | 35,271,616 triangles each, sampled Chamfer 0 |
| 768³ | OOM | 594.92 | — | 5,756 | Dense comparison unavailable |
| 1024³ | OOM | OOM | — | — | Paired comparison unavailable |

The largest paired improvement was at **512³**, with **21.3% lower median extraction time** and **54.1% lower sampled peak VRAM**. The sparse path also defers editing buffers used later for mesh optimization. At 768³ it completed where dense extraction could not fit on the test GPU. The sparse path still needs candidate densities, output indices and vertices, so it can exceed VRAM as the requested resolution increases. [Raw mesh data](../results/mesh_fox.csv)

**Surface agreement.** Bidirectional Chamfer measures the average nearest-point distance from samples on the first mesh to the second sample set and vice versa. The harness area-samples 100,000 points, pairs corresponding triangles, and uses the same barycentric positions on each pair to avoid random sampling differences on identical triangles. It also checks triangle count and paired vertex error. Zero sampled Chamfer says the evaluated samples coincide in these paired comparisons. Topology equivalence and mesh accuracy against a reference scan were not measured. [Geometry checks](../bench/compare.py) · [Raw mesh data](../results/mesh_fox.csv)

### Capture and scheduling

An archived end-to-end Fox run registered **24 of 24 uploaded photos**, exported a **449,844-triangle GLB** at 128³ and produced **six preview images**. The project verification records that Firefox opened the Three.js mesh and its controls. [Archived capture CSV](https://github.com/amolvyas-6/MAIN-EL/blob/797c94fa4155f2f3de9b61e17dfc95b37a22db4e/results/service_smoke.csv) · [Verification log](PROGRESS.md)

For the current scheduling CSV, the same four resized Fox photo subsets were queued before releasing the worker. All four jobs finished under each policy. Each used 250 training steps and a 128³ mesh grid. **Turnaround** runs from batch release to a job's completion and includes waiting. **Makespan** runs from batch release to the last completion. Device utilization includes CPU stages and idle time within the measured batch.

| Policy | Dispatch order by photo count | Mean turnaround | Makespan | Mean sampled GPU utilization |
| --- | --- | ---: | ---: | ---: |
| FIFO | 24 → 16 → 12 → 20 | 71.61 s | 111.16 s | 33.12% |
| SJF | 12 → 16 → 20 → 24 | 67.41 s | 114.35 s | 31.39% |

SJF lowered the mean turnaround by **5.9%** in this batch. The 24-photo job finished at 33.50 s under FIFO and at 114.35 s under SJF. The batch took longer to finish under SJF and had lower sampled utilization. This experiment measures the effect on one queue with one worker and one batch per policy. Results for repeated batches or different patterns of arrivals were not measured. [Raw scheduling data](../results/scheduling_capture.csv) · [Experiment setup](DEMO.md)

## 8. How three teammates can present it

| Speaker | Draw or show | Explain in your own words |
| --- | --- | --- |
| **1. CGVR and the capture** | Draw the fox, two cameras, one corresponding feature and a ray through one camera pixel. | “COLMAP recovers camera parameters and poses. The hash-grid NeRF learns density and appearance from posed photos. Rendering combines sample colors using opacity and transmittance. We can synthesize a new view or extract a surface from the trained field.” |
| **2. PAGP and ray traversal** | Draw occupied cells around the fox and a long empty approach. Use the five-voxel distance example. | “Exact EDT runs independent line sweeps along three axes. JFA propagates candidate seeds and can overestimate. We subtract the two voxel radii, respect cascade changes, and keep the sample phase. We verified exact image agreement with fixed-lattice voxel skipping. Empty advances fell, and elapsed time depended on the scene and renderer.” |
| **3. Sparse extraction, viewer and queue** | Draw one cube crossing the cheek, then use `[0, 6, 3, 9]` to show GPU output allocation. Toggle the mesh wireframe in Studio. | “The sparse path culls tiles, tests the density signs, then scans counts so threads can emit indexed geometry in parallel. The 512³ paired run used less time and VRAM and had zero sampled Chamfer. The service runs one capture at a time and the queue experiment shows how policy changes waiting time.” |

For the demo, open a completed capture and switch between a midpoint NeRF image and the orbitable mesh. Show the wireframe, then download the GLB. Open Measurements and point out which baseline each comparison uses. For a headless demonstration, `scripts/run.py` exposes `--use-distance-skip` and `--sparse-mesh` as separate flags. Omit them to use the original renderer and dense extraction. [Demo and reproduction commands](DEMO.md) · [Headless runner](../scripts/run.py)

### Questions the teacher may ask

- **Why train a NeRF if the final output is a mesh?** The NeRF learns a continuous scene representation from the photos. We can ask it for density at extraction sample positions and render it from novel cameras. The mesh packages one chosen surface for standard graphics tools.
- **Is the EDT a signed distance field for the fox?** It gives an unsigned center-to-center distance to voxels flagged by the occupancy grid. The fox surface comes from a different calculation, the threshold crossings of the sampled density field.
- **Why do you subtract two half-diagonals?** One covers displacement from the query voxel center to the ray point. The other covers the occupied region extending toward the ray from a seed center. Together they turn a center distance into a conservative clearance estimate.
- **Can more CUDA threads make JFA faster than exact EDT?** Available parallelism helps, and the work per thread, number of passes and memory traffic also matter. On the 128³ fixture the measured exact version was faster.
- **Can a tile include occupied cells and still produce no mesh?** Yes. A tile whose sampled values all exceed the isovalue lies entirely on one side of the surface as far as marching cubes can tell. Its cells have no crossing edges.
- **Does sparse marching cubes remove atomics everywhere?** Scanned offsets eliminate atomic allocation in geometry emission. Other stages, such as accumulating contributions to vertex normals, can still need synchronized accumulation.
- **How can the two outputs look different?** Volume rendering can represent semitransparent detail and color that varies with viewing direction. The mesh keeps a single density surface, vertex colors, and normals for rasterized shading.
- **Would SJF always keep the GPU busier?** The worker also runs CPU pose recovery. Job order changes when each capture waits and finishes, while the recorded GPU utilization depends on the stages and durations of that batch.
