# Connected Component Labeling

Find and count connected regions in a binary image with Python and NumPy.
Compare iterative and recursive depth-first search (DFS) with Union-Find
using **4 or 8 neighbors**.

![A 64 × 64 checkerboard followed by its 4-connected and 8-connected label maps](results/visualization/representative_checkerboard_rho0p5_42.png)

On this checkerboard, none of the white pixels share an edge. Counting only
edges gives **2,048 components**. Allowing diagonal steps connects every
white pixel into **one component**.

## Quick start

From the repository root, install the [dependencies](requirements.txt) with
Python 3.9 or later and try the checkerboard.

```bash
python -m pip install -r requirements.txt
python main.py --mode run --pattern checkerboard
```

```text
union_find optimized (4-connectivity): 2048 components
union_find optimized (8-connectivity): 1 components
```

Add `--show` to open the figure or `--save-image checkerboard.png` to save it.
Use `--mode run` for a single image. Running `python main.py` with no options
starts the full benchmark.

## Use your own image

```python
import numpy as np
from union_find import union_find_optimized
from validator import validate

image = np.array([[1, 0, 1, 0],
                  [1, 1, 1, 0],
                  [0, 0, 0, 1]], dtype=np.uint8)

labels, count = union_find_optimized(image, connectivity=4)
assert validate(image, labels, connectivity=4, count=count)
print(count)            # 2
print(labels.tolist())  # [[1, 0, 1, 0], [1, 1, 1, 0], [0, 0, 0, 2]]
```

For a file, import `load_binary_image` from [image_generator.py](image_generator.py)
and use `image = load_binary_image("mask.png")` in place of the array above.
The loader also accepts `.npy` files. It thresholds grayscale values and
averages RGB channels before thresholding color images.

All six functions take a 2D `uint8` array of zeros and ones and leave it
unchanged. They return an `int32` label map of the same shape and a count.
Background stays at `0`. Each region gets an ID from `1` to `count`.
Python calls default to 4 neighbors. The CLI tries both rules by default.

| Implementation | Baseline | Optimized |
| --- | --- | --- |
| [Iterative DFS](dfs_iterative.py) | Stack of pixel coordinates | Flat indices and a byte mask for unvisited pixels |
| [Recursive DFS](dfs_recursive.py) | Recursive calls with bounds checks | A zero border and fixed neighbor offsets |
| [Union-Find](union_find.py) | Provisional labels and a second pass over roots | Path halving and a NumPy lookup table |

For long paths or large connected regions, use iterative DFS or Union-Find.
Both recursive versions can hit Python’s recursion limit.

## Try the sample images

The CLI loads existing files from [images/](images/). The 51 samples use
seed 42 and square sizes of 32, 64 or 128 pixels. Use the Python API for
arbitrary files or new patterns and sizes.

```bash
python main.py --mode run --algorithm dfs_iterative --version baseline --pattern random --density 0.7 --connectivity 4
python main.py --mode run --algorithm dfs_recursive --pattern long_paths --component-count 8 --connectivity 8
python main.py --mode visualize
```

Each single run checks that the input is unchanged and validates the labels
with an independent breadth-first search. The last command saves three
side-by-side examples in [results/visualization/](results/visualization/).

## Tests and benchmarks

```bash
python validator.py
python main.py --mode compare --study resolution --repetitions 5 --output-directory results/local
```

The first command runs 26 reference checks on the validator. The second
compares all six implementations under both connectivity rules, recording
time and peak traced memory in separate runs. Choose `resolution`, `density`,
`components`, `patterns` or `all` for `--study`.

Browse the [saved measurements](results/comparison/final/) or open
[GUIDE.html](GUIDE.html) **locally in a browser**
for a step-by-step example, a function reference and a guide to the CSV files.
