# Connected Component Labeling in Binary Images

This project studies connected-component labeling (CCL) in binary images with
4-connectivity and 8-connectivity. Each algorithm returns an `int32` label
matrix and a component count. Background pixels use label `0`; foreground
components use consecutive labels starting at `1`. Algorithms must not modify
their input image.

## Project structure and team

| File | Purpose |
| --- | --- |
| `main.py` | Command-line runner and final comparison of all versions |
| `image_generator.py` | Reproducible image generation, I/O, and display helpers |
| `images/` | Shared, saved PNG inputs used by tests and experiments |
| `validator.py` | Independent BFS-based correctness validator and reference tests |
| `complexity.py` | Shared time/memory measurement, CSV, graph, and experiment tools |
| `dfs_iterative.py` | Pair 1: iterative DFS and optimized version |
| `dfs_recursive.py` | Pair 2: recursive DFS and optimized version |
| `union_find.py` | Pair 3: Union-Find and optimized version |
| `results/` | Automatically created CSV measurements, summaries, and graphs |

The project PDF is `Algorithmique_et_Complexité__Projet.pdf`. The group has
exactly six students, organized as three pairs:

For a detailed walkthrough of the shared validator, image generator, and
complexity tools, open [`COMMON_MODULES_GUIDE.html`](./COMMON_MODULES_GUIDE.html)
in a browser.

1. **Pair 1 — Iterative DFS:** implement and study iterative DFS, its optimized
   version, both connectivities, correctness, complexity, experiments, graphs,
   and its report section.
2. **Pair 2 — Recursive DFS:** implement and study recursive DFS and its
   optimized recursive version, including recursion depth and failures, both
   connectivities, complexity, experiments, graphs, and its report section.
3. **Pair 3 — Union-Find:** implement and study the disjoint-set structure and
   two-pass CCL, both connectivities, correctness, complexity, optimizations,
   experiments, graphs, and its report section.

Each pair should work only in its own algorithm file. The common modules are
already shared, and importing one pair's module does not run experiments or
import either of the other pairs.

## Setup

Use Python 3.9 or newer and install the two direct dependencies:

```bash
python -m pip install -r requirements.txt
```

NumPy and Matplotlib are the only required third-party packages. Pillow is
provided as a Matplotlib dependency for common image formats.

Generate the shared default input dataset once before running pair experiments:

```bash
python image_generator.py
```

This prepares the 51 default PNG cases in `images/`. Existing valid images are
reused. The dataset files are shared input assets, not measurement results.
The `images/` folder is not ignored by Git, so the generated inputs can be
included in the project commit.

## Image generation

`generate_image(height, width, density=0.3, pattern="random", seed=42, ...)`
returns a `uint8` NumPy array with values `0` and `1`. A fixed seed makes
random images reproducible. Density is a target for random images and does
not describe the actual density of every structured pattern;
`calculate_density(image)` returns the actual density.

The project workflow is to generate and save test images first, then load
those same files for algorithm tests and measurements. `python image_generator.py`
creates the default suite. `generate_image_dataset(...)` can create another suite, and
`save_image_to_dataset(...)` can prepare one custom case. During
tests, use `load_image_from_dataset(...)`; it never silently creates a missing
file. Filenames encode the image parameters, and a fixed seed makes the
generated files repeatable.

Supported patterns are `random`, `isolated_pixels`, `large_regions`,
`checkerboard`, `geometric_shapes`, `long_paths`, `empty`, and `full`.
`component_count`, `component_size`, and `component_sizes` control component
counts/sizes in applicable structured patterns:

- Isolated pixels have exactly the requested count for both connectivities,
  provided they fit on the every-other-row/column grid.
- Tiled large regions and geometric shapes have the requested count under both
  connectivities when their sizes fit with the required blank border.
- Horizontal long paths have the requested count under both connectivities
  when the paths fit with an empty row between them.
- A checkerboard has one foreground component per selected foreground pixel
  under 4-connectivity; diagonal foreground pixels may join under
  8-connectivity.
- Random images do not guarantee an exact component count.

`load_image_from_dataset` loads a saved project input from `images/`.
`image_dataset_path` returns the filename for a parameter set. For custom
images, `save_image_to_dataset` generates and saves one case;
`save_binary_image` and `load_binary_image` also support `.npy` arrays and
common Matplotlib-readable/writable formats. `display_binary_image`,
`display_labeled_image`, and `display_comparison` provide simple visualization.

Example:

```python
from image_generator import calculate_density, load_image_from_dataset

image = load_image_from_dataset(
    64, 64, density=0.2, pattern="large_regions", seed=42, component_count=8
)
print(calculate_density(image))
```

Prepare a custom structured input once if it is not part of the shared suite:

```python
from image_generator import save_image_to_dataset

save_image_to_dataset(
    64, 64, pattern="large_regions", seed=42,
    component_count=4, component_size=(8, 12),
)
```

## Validation

All algorithm versions use the interface:

```python
labels, count = algorithm(image, connectivity=4)
```

The input image must be `uint8`, and the label matrix must be `int32`.
`validate(image, labels, connectivity=4, count=count)` independently traverses
foreground pixels with BFS. It checks dimensions, background and foreground
labels, connectivity, distinctness of disconnected components, count, and
consecutive numbering. It returns `True` for a valid result and `False` for an
invalid result; unsupported connectivity raises `ValueError`.

Run the fixed tests, which include both connectivity rules, the PDF example,
edge cases, and intentionally incorrect outputs:

```bash
python validator.py
```

## Time, memory, and graphs

`complexity.py` reuses the labs' `measure_complexity(function, input_sizes,
repetitions=5)` and `analyze_complexity(...)` wrapper model. Input images must
be loaded from `images/` before measurement; pass wrappers that accept the
total pixel count (`height * width`) and run only the algorithm. The shared parameter
constants (`IMAGE_SIZES`, `DENSITIES`, `PATTERNS`, `RANDOM_SEEDS`,
`CONNECTIVITY_VALUES`, `COMPONENT_COUNTS`, and `REPETITIONS`) are easy to edit
in `complexity.py` or in each pair's runner.

`measure_memory` and `analyze_memory` use `tracemalloc` to report peak tracked
allocations in bytes. `tracemalloc` does not necessarily measure complete
process memory or all native-library allocations. Time and memory are measured
separately. Failures, including `RecursionError`, are reported and saved in
CSV rather than counted as zero.

`compare_performance(functions, input_sizes, ...)` plots multiple wrappers on
one graph. `run_algorithm_experiments(...)` loads each selected saved image and
validates every algorithm/image/connectivity combination before measuring.
Structured-image CSVs distinguish the requested density from the actual
foreground density; target density is left blank when it does not control the
structured pattern. Shared-comparison and pair-runner output names include
their experiment parameters, and a repeated run receives a new name instead of
replacing existing results. The separate `union_find_analysis.py` extended
study retains fixed output filenames and replaces those files when rerun; its
different protocol is not reused as a direct cross-algorithm comparison.
Measurements are saved as CSV,
and graphs are saved automatically. Memory graphs select readable bytes, KiB,
or MiB units. Output directories are created as needed:

```text
results/
    dfs_iterative/
    dfs_recursive/
    union_find/
    comparison/
```

Run a pair's independent test and experiment entry point after implementing its
two functions:

```bash
python dfs_iterative.py
python dfs_recursive.py
python union_find.py
```

The skeletons report unfinished or failing preflight checks and do not produce
fake measurement data. Run `python image_generator.py` first if the shared
input dataset is not present. Graphs are saved automatically; open the saved
image files to view them.

## Final comparison

`main.py` validates the six implementations, then compares baseline versions
and optimized versions separately. It preloads the shared images and performs
validation before either timing or memory measurement. Run all four studies:

```bash
python main.py
```

Choose one study when needed:

```bash
python main.py --study resolution
python main.py --study density
python main.py --study components
python main.py --study patterns
```

The four studies use the shared resolution set, two random densities, two
large-region component counts, and eight patterns. They use seed 42, five
repetitions, and both connectivity rules by default. Change the seed or number
of repetitions explicitly, or send all output to a temporary directory:

```bash
python main.py --study all --seed 42 --repetitions 5
python main.py --study resolution --output-directory temporary-results
```

Resolution uses random images at density 0.2; density uses 128x128 random
images; component count uses 64x64 large-region images; and pattern compares
64x64 images. CSV files record actual foreground density separately from
target density. Recursive DFS `RecursionError` is retained as a failure, never
as a zero measurement. Each study saves time and memory graphs, individual
trial CSVs, preflight results, measured speedups and memory differences, and
the software and hardware environment under `results/comparison/final/`.

## Individual runs and visualizations

Run one algorithm and display or save its labeling:

```bash
python main.py --mode run --algorithm union_find --version optimized \
  --pattern checkerboard --connectivity both --show
python main.py --mode run --algorithm union_find --pattern random \
  --connectivity both --save-image
```

`--save-image` accepts an optional output path; without one, the figure is
saved under `results/visualization/`. Generate three representative figures
showing the binary input, both connectivity results, and their component
counts with:

```bash
python main.py --mode visualize
```

Repeated visualization runs use new filenames rather than replacing figures.

## Report guidance

Each pair should contribute a concise section with:

1. Algorithm presentation.
2. Implementation and data structures.
3. Theoretical time complexity.
4. Theoretical space complexity.
5. Experimental results and graphs.
6. Proposed optimizations.
7. Comparison before and after optimization.
8. Interpretation and discussion.

The **entire final report must not exceed 10 pages**. Include the experimental
hardware/software environment and discuss the conditions in which an
optimization helps. Students should write their own theoretical analysis,
interpretation, and report text; this README is only a shared outline.
