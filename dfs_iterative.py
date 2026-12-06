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
    """Return ``(labels, count)`` using Pair 1's optimized iterative DFS.

    TODO for Pair 1:
    - Investigate candidate optimizations and explain their trade-offs.
    - Implement the selected optimization while preserving the same interface.
    - Validate the result and compare it with ``dfs_iterative``.
    """
    raise NotImplementedError("To be implemented by Pair 1")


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
