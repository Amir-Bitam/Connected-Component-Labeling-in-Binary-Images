import numpy as np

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


_NEIGHBOR_OFFSETS = {
    4: ((-1, 0), (1, 0), (0, -1), (0, 1)),  # Edge-sharing neighbors.
    8: (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ),  # Edge-sharing and diagonal neighbors.
}


def _validate_input(image, connectivity):
    """Check input shape, type, and connectivity."""
    if connectivity not in _NEIGHBOR_OFFSETS:
        raise ValueError("connectivity must be 4 or 8")  # Only these rules are supported.

    image = np.asarray(image)  # Use a NumPy view of the supplied image.
    if image.ndim != 2:
        raise ValueError("image must be a two-dimensional array")  # Coordinates use row and column.
    if image.dtype != np.dtype(np.uint8):
        raise TypeError("image must have dtype uint8")  # Match the project image format.
    return image


def _dfs_visit(image, labels, row, column, label, connectivity):
    """Visit and label one foreground component recursively."""
    height, width = image.shape  # Needed to reject coordinates outside the image.
    if row < 0 or row >= height or column < 0 or column >= width:
        return  # Do not visit outside the image.
    if image[row, column] != 1 or labels[row, column] != 0:
        return  # Stop on background or a pixel that was already labeled.

    labels[row, column] = label  # Mark first so recursion cannot revisit this pixel.
    for row_offset, column_offset in _NEIGHBOR_OFFSETS[connectivity]:
        _dfs_visit(
            image,
            labels,
            row + row_offset,  # Move to the neighboring row.
            column + column_offset,  # Move to the neighboring column.
            label,
            connectivity,
        )


def dfs_recursive(image, connectivity=4):
    """Label components with recursive depth-first search."""
    image = _validate_input(image, connectivity)  # Check the agreed input format.
    height, width = image.shape  # Read the image dimensions.
    labels = np.zeros((height, width), dtype=np.int32)  # Zero means unlabeled/background.
    count = 0  # The next component label starts at 1.

    for row in range(height):  # Scan each image row.
        for column in range(width):  # Scan each pixel in the row.
            if image[row, column] == 1 and labels[row, column] == 0:
                count += 1  # Found a new, not-yet-labeled component.
                _dfs_visit(image, labels, row, column, count, connectivity)

    return labels, count  # Return the label matrix and component total.


def dfs_recursive_optimized(image, connectivity=4):
    """Label components recursively using padded, flattened arrays."""
    image = _validate_input(image, connectivity)  # Use the same input checks as the baseline.
    height, width = image.shape  # Keep the original dimensions for the output crop.
    padded_width = width + 2  # Add a background column on each side.
    padded_image = np.zeros((height + 2, padded_width), dtype=np.uint8)  # Add a zero border.
    padded_image[1 : height + 1, 1 : width + 1] = image  # Copy the input into the padded interior.
    padded_labels = np.zeros((height + 2, padded_width), dtype=np.int32)  # Labels include padding.
    image_values = padded_image.ravel()  # Use flat indexes for neighbor access.
    label_values = padded_labels.ravel()  # Keep labels aligned with the flat image.

    if connectivity == 4:
        offsets = (-padded_width, -1, 1, padded_width)  # Up, left, right, and down.
    else:
        offsets = (
            -padded_width - 1,
            -padded_width,
            -padded_width + 1,
            -1,
            1,
            padded_width - 1,
            padded_width,
            padded_width + 1,
        )  # Add diagonal offsets for 8-connectivity.

    def visit(index, label):
        if image_values[index] != 1 or label_values[index] != 0:
            return  # Stop on padding, background, or a previously labeled pixel.

        label_values[index] = label  # Mark before recursion to prevent cycles.
        for offset in offsets:
            visit(index + offset, label)  # Recursively visit this neighbor.

    count = 0  # Assign consecutive labels to newly found components.
    for row in range(1, height + 1):  # Skip the padded top and bottom rows.
        row_start = row * padded_width  # Find this row's start in the flat arrays.
        for column in range(1, width + 1):  # Skip the padded left and right columns.
            index = row_start + column  # Convert this pixel to a flat index.
            if image_values[index] == 1 and label_values[index] == 0:
                count += 1  # This is the first pixel of another component.
                visit(index, count)  # Label its full component recursively.

    labels = padded_labels[1 : height + 1, 1 : width + 1].copy()  # Remove padding from the result.
    return labels, count  # Return labels in the original image shape.


def _run_experiments(show_graphs=False):
    run_algorithm_experiments(
        {
            "Baseline": dfs_recursive,  # Compare the direct coordinate version.
            "Optimized": dfs_recursive_optimized,  # Compare the padded flat-index version.
        },
        "dfs_recursive",  # Save output under results/dfs_recursive.
        load_image_from_dataset,  # Load saved images before timing.
        validate,  # Check outputs independently with BFS.
        image_sizes=IMAGE_SIZES,  # Use the shared image resolutions.
        densities=DENSITIES,  # Test the shared density values.
        patterns=("random", "isolated_pixels", "large_regions"),  # Test selected patterns.
        connectivity_values=CONNECTIVITY_VALUES,  # Run both connectivity rules.
        seeds=RANDOM_SEEDS,  # Keep random inputs reproducible.
        component_counts=(1, 8),  # Test two structured component counts.
        repetitions=REPETITIONS,  # Repeat each measurement.
        show_graphs=show_graphs,  # Save graphs without opening windows by default.
    )


if __name__ == "__main__":
    _run_experiments()
