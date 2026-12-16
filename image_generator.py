"""Binary image generation, loading, saving, and visualization helpers."""

from pathlib import Path
import re
from typing import Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np


Size = Union[int, Tuple[int, int]]
DEFAULT_IMAGE_DIRECTORY = Path(__file__).resolve().parent / "images"


def _validate_dimensions(height: int, width: int) -> Tuple[int, int]:
    if isinstance(height, bool) or not isinstance(height, (int, np.integer)):
        raise TypeError("height must be an integer")
    if isinstance(width, bool) or not isinstance(width, (int, np.integer)):
        raise TypeError("width must be an integer")
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    return int(height), int(width)


def _normalize_sizes(
    component_count: int,
    component_size: Optional[Size],
    component_sizes: Optional[Sequence[Size]],
) -> Sequence[Tuple[int, int]]:
    if component_sizes is not None and component_size is not None:
        raise ValueError("Use component_size or component_sizes, not both")

    sizes = component_sizes
    if sizes is None:
        sizes = [component_size] * component_count
    elif len(sizes) != component_count:
        raise ValueError("component_sizes must contain one size per component")

    normalized = []
    for size in sizes:
        if size is None:
            raise ValueError("A component size is required")
        if isinstance(size, (int, np.integer)) and not isinstance(size, bool):
            component_height = component_width = int(size)
        elif (
            isinstance(size, (tuple, list))
            and len(size) == 2
            and all(isinstance(value, (int, np.integer)) for value in size)
        ):
            component_height, component_width = int(size[0]), int(size[1])
        else:
            raise TypeError("Component sizes must be integers or (height, width)")
        if component_height <= 0 or component_width <= 0:
            raise ValueError("Component sizes must be positive")
        normalized.append((component_height, component_width))
    return normalized


def _place_structured_components(
    image: np.ndarray,
    component_count: int,
    component_size: Optional[Size],
    component_sizes: Optional[Sequence[Size]],
    pattern: str,
) -> None:
    sizes = _normalize_sizes(component_count, component_size, component_sizes)
    maximum_height = max((size[0] for size in sizes), default=1)
    maximum_width = max((size[1] for size in sizes), default=1)
    row_stride = maximum_height + 2
    column_stride = maximum_width + 2
    row_starts = list(range(0, image.shape[0] - maximum_height + 1, row_stride))
    column_starts = list(range(0, image.shape[1] - maximum_width + 1, column_stride))
    capacity = len(row_starts) * len(column_starts)
    if component_count > capacity:
        raise ValueError(
            "The requested components do not fit with an empty border between them"
        )

    positions = [(row, column) for row in row_starts for column in column_starts]
    for index in range(component_count):
        row, column = positions[index]
        shape_height, shape_width = sizes[index]
        if pattern == "large_regions":
            image[row : row + shape_height, column : column + shape_width] = 1
            continue

        shape_type = index % 3
        rows, columns = np.ogrid[:shape_height, :shape_width]
        center_row = (shape_height - 1) / 2
        center_column = (shape_width - 1) / 2
        if shape_type == 0:
            mask = (
                ((rows - center_row) / max(center_row + 0.5, 0.5)) ** 2
                + ((columns - center_column) / max(center_column + 0.5, 0.5)) ** 2
                <= 1
            )
        elif shape_type == 1:
            mask = np.abs(rows - center_row) + np.abs(columns - center_column) <= (
                shape_height + shape_width
            ) / 2
        else:
            mask = np.ones((shape_height, shape_width), dtype=bool)
        image[row : row + shape_height, column : column + shape_width][mask] = 1


def generate_image(
    height: int,
    width: int,
    density: float = 0.3,
    pattern: str = "random",
    seed: Optional[int] = 42,
    component_count: Optional[int] = None,
    component_size: Optional[Size] = None,
    component_sizes: Optional[Sequence[Size]] = None,
) -> np.ndarray:
    """Generate a uint8 binary image with an optional reproducible structure.

    ``density`` controls the random pattern and the default count of isolated
    pixels. Structured patterns use ``component_count`` and optional component
    sizes instead. Isolated pixels are mutually disconnected for both
    connectivities. Tiled regions, geometric shapes, and horizontal paths are
    separated so their requested counts are exact for both connectivities.
    A checkerboard has one component per foreground pixel under 4-connectivity;
    its diagonal pixels can connect under 8-connectivity.
    """
    height, width = _validate_dimensions(height, width)
    if not isinstance(density, (int, float, np.integer, np.floating)):
        raise TypeError("density must be a number between 0 and 1")
    if not np.isfinite(density) or not 0 <= density <= 1:
        raise ValueError("density must be between 0 and 1")
    if not isinstance(pattern, str):
        raise TypeError("pattern must be a string")
    if component_count is not None:
        if (
            isinstance(component_count, bool)
            or not isinstance(component_count, (int, np.integer))
            or component_count < 0
        ):
            raise ValueError("component_count must be a non-negative integer")
        component_count = int(component_count)
    if component_sizes is not None and component_count is None:
        component_count = len(component_sizes)
    if component_size is not None and component_sizes is not None:
        raise ValueError("Use component_size or component_sizes, not both")

    pattern = pattern.lower()
    supported_patterns = {
        "random",
        "isolated",
        "isolated_pixels",
        "large_regions",
        "checkerboard",
        "geometric",
        "geometric_shapes",
        "long_paths",
        "empty",
        "full",
    }
    if pattern not in supported_patterns:
        raise ValueError(
            "pattern must be one of: " + ", ".join(sorted(supported_patterns))
        )
    rng = np.random.default_rng(seed)
    image = np.zeros((height, width), dtype=np.uint8)

    if pattern == "random":
        if (
            component_count is not None
            or component_size is not None
            or component_sizes is not None
        ):
            raise ValueError("Component controls are not available for random images")
        return (rng.random((height, width)) < density).astype(np.uint8)
    if pattern == "empty":
        if component_count not in (None, 0):
            raise ValueError("An empty image must have zero components")
        return image
    if pattern == "full":
        if component_count not in (None, 1):
            raise ValueError("A full image has one component")
        image.fill(1)
        return image

    if pattern in ("isolated", "isolated_pixels"):
        if component_size is not None or component_sizes is not None:
            raise ValueError("Isolated pixels always have size 1")
        capacity = ((height + 1) // 2) * ((width + 1) // 2)
        if component_count is None:
            component_count = min(capacity, int(round(density * height * width)))
        if component_count > capacity:
            raise ValueError(
                "Too many isolated pixels for the image dimensions and 8-connectivity"
            )
        positions = [
            (row, column)
            for row in range(0, height, 2)
            for column in range(0, width, 2)
        ]
        for row, column in positions[:component_count]:
            image[row, column] = 1
        return image

    if pattern == "checkerboard":
        if component_size is not None or component_sizes is not None:
            raise ValueError("Component sizes do not apply to a checkerboard")
        rows, columns = np.indices((height, width))
        image = ((rows + columns) % 2 == 0).astype(np.uint8)
        if component_count is not None:
            positions = list(zip(*np.where(image == 1)))
            if component_count > len(positions):
                raise ValueError("component_count exceeds checkerboard foreground pixels")
            image.fill(0)
            for row, column in positions[:component_count]:
                image[row, column] = 1
        return image

    if pattern in ("large_regions", "geometric", "geometric_shapes"):
        if component_count is None:
            component_count = 1
        if component_size is None and component_sizes is None:
            grid_side = max(1, int(np.ceil(np.sqrt(max(component_count, 1)))))
            default_size = max(1, min(height, width) // (2 * grid_side))
            component_size = default_size
        structured_pattern = (
            "large_regions" if pattern == "large_regions" else "geometric_shapes"
        )
        _place_structured_components(
            image,
            component_count,
            component_size,
            component_sizes,
            structured_pattern,
        )
        return image

    if pattern == "long_paths":
        if component_sizes is not None and component_size is not None:
            raise ValueError("Use component_size or component_sizes, not both")
        if component_sizes is not None:
            lengths = list(component_sizes)
            if any(not isinstance(length, (int, np.integer)) for length in lengths):
                raise TypeError("Long-path component sizes must be integer lengths")
            if component_count is not None and component_count != len(lengths):
                raise ValueError("component_count must match component_sizes")
            component_count = len(lengths)
        else:
            component_count = 1 if component_count is None else component_count
            if (
                isinstance(component_size, bool)
                or not isinstance(component_size, (int, np.integer))
            ):
                if component_size is not None:
                    raise TypeError("Long-path component_size must be an integer length")
            lengths = [width if component_size is None else component_size] * component_count
        if any(
            isinstance(length, bool)
            or not isinstance(length, (int, np.integer))
            or length <= 0
            for length in lengths
        ):
            raise ValueError("Long-path lengths must be positive integers")
        if any(length > width for length in lengths):
            raise ValueError("Each horizontal path must fit within the image width")
        if component_count > (height + 1) // 2:
            raise ValueError("The requested paths do not fit with an empty row between them")
        for index, length in enumerate(lengths):
            image[index * 2, : int(length)] = 1
        return image

    return image


def calculate_density(image: np.ndarray) -> float:
    """Return the actual foreground-pixel density of a binary image."""
    array = np.asarray(image)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("image must be a non-empty two-dimensional array")
    if not np.isin(array, (0, 1)).all():
        raise ValueError("image values must be 0 or 1")
    return float(np.count_nonzero(array) / array.size)


def _as_binary_image(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 3:
        if array.shape[2] < 3:
            raise ValueError("Color images must have at least three channels")
        array = array[:, :, :3].astype(float).mean(axis=2)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("image must contain a non-empty two-dimensional image")
    if np.isin(array, (0, 1)).all():
        return array.astype(np.uint8)
    threshold = 0.5 if float(np.nanmax(array)) <= 1 else 127.5
    return (array > threshold).astype(np.uint8)


def load_binary_image(path: Union[str, Path]) -> np.ndarray:
    """Load a NumPy or common image file and convert it to a uint8 binary array."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        image = np.load(path, allow_pickle=False)
    else:
        image = plt.imread(path)
    return _as_binary_image(image)


def save_binary_image(image: np.ndarray, path: Union[str, Path]) -> None:
    """Save a binary image as a NumPy array or a Matplotlib-supported image."""
    array = _as_binary_image(image)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".npy":
        np.save(path, array)
    else:
        plt.imsave(path, array, cmap="gray", vmin=0, vmax=1)


def _dataset_component_count(pattern: str, component_count: Optional[int]):
    if component_count is not None:
        return component_count
    if pattern in ("large_regions", "geometric", "geometric_shapes", "long_paths", "full"):
        return 1
    if pattern == "empty":
        return 0
    return None


def _dataset_density(
    pattern: str, density: Optional[float], component_count: Optional[int]
) -> Optional[float]:
    if pattern == "random" or (
        pattern in ("isolated", "isolated_pixels") and component_count is None
    ):
        return density
    return None


def _size_token(size: Optional[Size]) -> str:
    if size is None:
        return "default"
    if isinstance(size, (int, np.integer)):
        return str(int(size))
    return "x".join(str(int(value)) for value in size)


def image_dataset_path(
    height: int,
    width: int,
    density: Optional[float] = 0.3,
    pattern: str = "random",
    seed: Optional[int] = 42,
    component_count: Optional[int] = None,
    component_size: Optional[Size] = None,
    component_sizes: Optional[Sequence[Size]] = None,
    output_directory: Optional[Union[str, Path]] = None,
) -> Path:
    """Return the deterministic path used to store one generated dataset image."""
    height, width = _validate_dimensions(height, width)
    if not isinstance(pattern, str):
        raise TypeError("pattern must be a string")
    if component_size is not None and component_sizes is not None:
        raise ValueError("Use component_size or component_sizes, not both")
    pattern = pattern.lower()
    density = _dataset_density(pattern, density, component_count)
    component_count = _dataset_component_count(pattern, component_count)

    density_token = (
        "none"
        if density is None
        else re.sub(
            r"[^A-Za-z0-9_-]",
            "_",
            repr(float(density)).replace("-", "m").replace(".", "p"),
        )
    )
    seed_token = "none" if seed is None else re.sub(r"[^A-Za-z0-9_-]", "_", str(seed))
    count_token = "default" if component_count is None else str(component_count)
    if component_sizes is None:
        sizes_token = _size_token(component_size)
    else:
        sizes_token = "list-" + "_".join(_size_token(size) for size in component_sizes)
    sizes_token = re.sub(r"[^A-Za-z0-9_-]", "_", sizes_token)
    filename = (
        "{}_h{}_w{}_d{}_seed{}_count{}_size{}.png".format(
            pattern, height, width, density_token, seed_token, count_token, sizes_token
        )
    )
    directory = (
        Path(output_directory)
        if output_directory is not None
        else DEFAULT_IMAGE_DIRECTORY
    )
    return directory / filename


def save_image_to_dataset(
    height: int,
    width: int,
    density: float = 0.3,
    pattern: str = "random",
    seed: Optional[int] = 42,
    component_count: Optional[int] = None,
    component_size: Optional[Size] = None,
    component_sizes: Optional[Sequence[Size]] = None,
    output_directory: Optional[Union[str, Path]] = None,
    overwrite: bool = False,
) -> Path:
    """Generate and save one image; reuse a valid saved file unless overwriting."""
    path = image_dataset_path(
        height,
        width,
        density,
        pattern,
        seed,
        component_count,
        component_size,
        component_sizes,
        output_directory,
    )
    if path.exists() and not overwrite:
        load_image_from_dataset(
            height,
            width,
            density,
            pattern,
            seed,
            component_count,
            component_size,
            component_sizes,
            output_directory,
        )
        return path

    image = generate_image(
        height,
        width,
        density=density,
        pattern=pattern,
        seed=seed,
        component_count=component_count,
        component_size=component_size,
        component_sizes=component_sizes,
    )
    save_binary_image(image, path)
    return path


def load_image_from_dataset(
    height: int,
    width: int,
    density: Optional[float] = 0.3,
    pattern: str = "random",
    seed: Optional[int] = 42,
    component_count: Optional[int] = None,
    component_size: Optional[Size] = None,
    component_sizes: Optional[Sequence[Size]] = None,
    output_directory: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Load a previously generated image; never generates a missing image."""
    path = image_dataset_path(
        height,
        width,
        density,
        pattern,
        seed,
        component_count,
        component_size,
        component_sizes,
        output_directory,
    )
    if not path.is_file():
        raise FileNotFoundError(
            "Saved dataset image not found: {}. Run `python image_generator.py` "
            "for defaults or call save_image_to_dataset(...) for this case.".format(
                path
            )
        )
    image = load_binary_image(path)
    if image.shape != (height, width):
        raise ValueError(
            "Saved image {} has shape {}, expected {}".format(
                path, image.shape, (height, width)
            )
        )
    return image


def generate_image_dataset(
    output_directory: Optional[Union[str, Path]] = None,
    image_sizes: Optional[Sequence[Tuple[int, int]]] = None,
    densities: Optional[Sequence[float]] = None,
    patterns: Optional[Sequence[str]] = None,
    seeds: Optional[Sequence[int]] = None,
    component_counts: Optional[Sequence[int]] = None,
    overwrite: bool = False,
) -> Sequence[Path]:
    """Prepare the shared experiment dataset before running algorithms.

    Defaults come from ``complexity.py``. Random images are generated for each
    density and seed. Structured patterns are saved for their default form and
    requested component counts. Existing files are checked and reused unless
    ``overwrite`` is true.
    """
    from complexity import (
        COMPONENT_COUNTS,
        DENSITIES,
        IMAGE_SIZES,
        PATTERNS,
        RANDOM_SEEDS,
    )

    image_sizes = IMAGE_SIZES if image_sizes is None else image_sizes
    densities = DENSITIES if densities is None else densities
    patterns = PATTERNS if patterns is None else patterns
    seeds = RANDOM_SEEDS if seeds is None else seeds
    component_counts = (
        COMPONENT_COUNTS if component_counts is None else component_counts
    )
    if not image_sizes or not patterns or not seeds:
        raise ValueError("image_sizes, patterns, and seeds must not be empty")

    paths = []
    seen_paths = set()
    for pattern in patterns:
        if pattern == "random":
            configurations = [(density, None) for density in densities]
        elif pattern in ("isolated", "isolated_pixels"):
            configurations = (
                [(density, None) for density in densities]
                + [(None, count) for count in component_counts]
            )
        elif pattern == "checkerboard":
            configurations = [(None, None)] + [
                (None, count) for count in component_counts
            ]
        elif pattern == "empty":
            configurations = [(None, None)]
        elif pattern == "full":
            configurations = [(None, None)]
        else:
            configurations = [(None, count) for count in component_counts]
            if not configurations:
                configurations = [(None, None)]

        for density, component_count in configurations:
            generation_density = 0.3 if density is None else density
            for seed in seeds:
                for height, width in image_sizes:
                    path = save_image_to_dataset(
                        height,
                        width,
                        density=generation_density,
                        pattern=pattern,
                        seed=seed,
                        component_count=component_count,
                        output_directory=output_directory,
                        overwrite=overwrite,
                    )
                    if path not in seen_paths:
                        paths.append(path)
                        seen_paths.add(path)
    return paths


def display_binary_image(image: np.ndarray, title: str = "Binary image") -> None:
    """Display a binary image using black for background and white for foreground."""
    array = _as_binary_image(image)
    plt.figure()
    plt.imshow(array, cmap="gray", vmin=0, vmax=1)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def display_labeled_image(
    labels: np.ndarray, title: str = "Connected components"
) -> None:
    """Display each positive label in a different color and the background in black."""
    array = np.asarray(labels)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("labels must be a non-empty two-dimensional array")
    if not np.issubdtype(array.dtype, np.integer) or np.any(array < 0):
        raise ValueError("labels must contain non-negative integers")
    component_count = int(array.max())
    color_map = plt.get_cmap("nipy_spectral", max(component_count, 1))
    plt.figure()
    plt.imshow(
        np.ma.masked_equal(array, 0),
        cmap=color_map,
        vmin=0.5,
        vmax=max(component_count, 1) + 0.5,
        interpolation="nearest",
    )
    plt.gca().set_facecolor("black")
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def display_comparison(
    image: np.ndarray,
    labels: np.ndarray,
    image_title: str = "Binary image",
    labels_title: str = "Connected components",
    axes=None,
    show: bool = True,
) -> None:
    """Display an input image and its labeled result side by side."""
    binary = _as_binary_image(image)
    label_array = np.asarray(labels)
    if label_array.shape != binary.shape:
        raise ValueError("image and labels must have the same dimensions")
    if not np.issubdtype(label_array.dtype, np.integer) or np.any(label_array < 0):
        raise ValueError("labels must contain non-negative integers")
    component_count = int(label_array.max())
    color_map = plt.get_cmap("nipy_spectral", max(component_count, 1))
    if axes is None:
        figure, axes = plt.subplots(1, 2)
    else:
        if len(axes) != 2:
            raise ValueError("axes must contain two Matplotlib axes")
        figure = axes[0].figure
    axes[0].imshow(binary, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(image_title)
    axes[1].imshow(
        np.ma.masked_equal(label_array, 0),
        cmap=color_map,
        vmin=0.5,
        vmax=max(component_count, 1) + 0.5,
        interpolation="nearest",
    )
    axes[1].set_facecolor("black")
    axes[1].set_title(labels_title)
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    if show:
        plt.show()


if __name__ == "__main__":
    dataset_paths = generate_image_dataset()
    print(
        "Prepared {} input images in {}".format(
            len(dataset_paths), DEFAULT_IMAGE_DIRECTORY
        )
    )
