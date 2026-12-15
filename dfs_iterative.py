"""Pair 1 skeleton: Connected Component Labeling with iterative DFS."""

from complexity import (
    CONNECTIVITY_VALUES,
    DENSITIES,
    IMAGE_SIZES,
    RANDOM_SEEDS,
    REPETITIONS,
    run_algorithm_experiments,
)
from image_generator import load_image_from_dataset
from validator import validate
from array import array
import numpy as np

def dfs_iterative(image, connectivity=4):
    if connectivity == 4:
        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    elif connectivity == 8:
        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1),
                   (-1, -1), (-1, 1), (1, -1), (1, 1)]
    else:
        raise ValueError("connectivity must be 4 or 8")

    height, width = image.shape
    labels = np.zeros((height, width), dtype=np.int32)
    count = 0

    for r in range(height):
        for c in range(width):
            if image[r, c] == 1 and labels[r, c] == 0:
                count += 1
                labels[r, c] = count
                stack = [(r, c)]
                while stack:
                    cr, cc = stack.pop()
                    for dr, dc in offsets:
                        nr, nc = cr + dr, cc + dc
                        if (0 <= nr < height and 0 <= nc < width
                                and image[nr, nc] == 1 and labels[nr, nc] == 0):
                            labels[nr, nc] = count
                            stack.append((nr, nc))
    return labels, count




def dfs_iterative_optimized(image, connectivity=4):
    """Return ``(labels, count)`` using an optimized iterative DFS.

    Optimizations compared with ``dfs_iterative``:
    1. The image is padded with a 1-pixel background border, so no bounds
       test is needed in the inner loop.
    2. The padded image is flattened to 1D; a pixel is one integer index and
       a neighbor is ``index + offset`` (no (row, col) tuples are allocated).
    3. A single ``bytearray`` ``free`` replaces the two checks
       ``image == 1 and labels == 0``: 1 means "foreground, not yet visited".
       Visiting a pixel sets it to 0, so one lookup decides everything.
    4. Pixels are marked when pushed, so none is pushed twice.
    5. The scan uses ``bytearray.find`` (C speed) to jump to the next
       unvisited foreground pixel instead of testing every pixel in Python.
    6. Pure-Python scalar access to NumPy arrays is slow, so the labels are
       written to an ``array('i')`` and converted to NumPy once at the end.
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    image = np.asarray(image)
    height, width = image.shape
    padded_width = width + 2

    padded = np.zeros((height + 2, padded_width), dtype=np.uint8)
    padded[1:height + 1, 1:width + 1] = image
    free = bytearray(padded.tobytes())          # 1 = unvisited foreground
    labels_flat = array("i", bytes(4 * len(free)))

    w = padded_width
    if connectivity == 4:
        offsets = (-w, -1, 1, w)
    else:
        offsets = (-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1)

    count = 0
    find = free.find
    pos = find(1)
    while pos != -1:
        count += 1
        free[pos] = 0
        labels_flat[pos] = count
        stack = [pos]
        pop = stack.pop
        push = stack.append
        while stack:
            current = pop()
            for offset in offsets:
                neighbor = current + offset
                if free[neighbor]:
                    free[neighbor] = 0
                    labels_flat[neighbor] = count
                    push(neighbor)
        pos = find(1, pos + 1)

    labels = (
        np.frombuffer(labels_flat, dtype=np.int32)
        .reshape(height + 2, padded_width)[1:height + 1, 1:width + 1]
        .copy()
    )
    return labels, count


def _run_experiments(show_graphs=False):
    run_algorithm_experiments(
        {
            "Baseline": dfs_iterative,
            "Optimized": dfs_iterative_optimized,
        },
        "dfs_iterative",
        load_image_from_dataset,
        validate,
        image_sizes=IMAGE_SIZES,
        densities=DENSITIES,
        patterns=("random", "isolated_pixels", "large_regions"),
        connectivity_values=CONNECTIVITY_VALUES,
        seeds=RANDOM_SEEDS,
        component_counts=(1, 8),
        repetitions=REPETITIONS,
        show_graphs=show_graphs,
    )


if __name__ == "__main__":
    _run_experiments()
