"""Shared execution-time, traced-memory, CSV, and graph analysis tools.

Peak memory is measured with ``tracemalloc``. It tracks Python memory
allocations and may not include all memory used by the process or native
libraries.
"""

import csv
import re
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt


IMAGE_SIZES = [(32, 32), (64, 64), (128, 128)]
DENSITIES = (0.2, 0.7)
PATTERNS = (
    "random",
    "isolated_pixels",
    "large_regions",
    "checkerboard",
    "geometric_shapes",
    "long_paths",
    "empty",
    "full",
)
RANDOM_SEEDS = (42,)
CONNECTIVITY_VALUES = (4, 8)
COMPONENT_COUNTS = (1, 8)
REPETITIONS = 5
RESULTS_ROOT = Path(__file__).resolve().parent / "results"


def _run_trials(
    function: Callable[[int], Any],
    input_sizes: Sequence[int],
    repetitions: int,
    measurement: str,
) -> Tuple[List[Optional[float]], List[Dict[str, Any]]]:
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    averages = []
    records = []

    for size in input_sizes:
        successful_values = []
        size_failed = False
        for repetition in range(1, repetitions + 1):
            value = None
            status = "success"
            error = ""
            try:
                if measurement == "time":
                    start = time.perf_counter()
                    function(size)
                    value = time.perf_counter() - start
                else:
                    if tracemalloc.is_tracing():
                        raise RuntimeError(
                            "tracemalloc is already active; memory measurement "
                            "requires exclusive tracing"
                        )
                    tracemalloc.start()
                    try:
                        function(size)
                        _, peak = tracemalloc.get_traced_memory()
                        value = float(peak)
                    finally:
                        tracemalloc.stop()
                successful_values.append(value)
            except Exception as exception:
                size_failed = True
                status = "failed"
                error = "{}: {}".format(type(exception).__name__, exception)
                print(
                    "FAILED {} measurement for input size {} "
                    "(repetition {}): {}".format(
                        measurement, size, repetition, error
                    )
                )
            records.append({
                "input_size": size,
                "repetition": repetition,
                "value": value,
                "status": status,
                "error": error,
            })

        average = (
            sum(successful_values) / len(successful_values)
            if successful_values and not size_failed
            else None
        )
        averages.append(average)
        if average is not None:
            unit = "seconds" if measurement == "time" else "bytes"
            print(
                "Input size: {}, average {}: {}".format(
                    size, unit, "{:.8f}".format(average)
                )
            )
        else:
            print("Input size: {}, no complete measurement".format(size))
    return averages, records


def _write_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("input_size", "repetition", "value", "status", "error"),
        )
        writer.writeheader()
        writer.writerows(records)


def measure_complexity(
    function: Callable[[int], Any],
    input_sizes: Sequence[int],
    repetitions: int = 5,
    csv_path: Optional[Path] = None,
    records: Optional[List[Dict[str, Any]]] = None,
) -> List[Optional[float]]:
    """Return average execution time per size; failed sizes are ``None``.

    This keeps the earlier lab's ``function(size)`` wrapper interface. If any
    repetition for a size fails, that size has no average and the failure is
    reported instead of being treated as a zero-time result.
    """
    averages, trial_records = _run_trials(
        function, input_sizes, repetitions, "time"
    )
    if csv_path is not None:
        _write_csv(Path(csv_path), trial_records)
    if records is not None:
        records.extend(trial_records)
    return averages


def analyze_complexity(
    function: Callable[[int], Any],
    input_sizes: Sequence[int],
    repetitions: int = 5,
    label: str = "Execution time",
    output_directory: Optional[Path] = None,
    filename: str = "execution_time",
    show: bool = True,
) -> List[Optional[float]]:
    """Measure and save a single execution-time curve and its raw CSV trials."""
    trial_records = []
    values = measure_complexity(
        function, input_sizes, repetitions, records=trial_records
    )
    directory = Path(output_directory) if output_directory else RESULTS_ROOT / "comparison"
    _save_analysis(
        {label: values},
        input_sizes,
        "time",
        directory,
        filename,
        "Execution time versus input size",
        trial_records,
        show,
    )
    return values


def measure_memory(
    function: Callable[[int], Any],
    input_sizes: Sequence[int],
    repetitions: int = 5,
    csv_path: Optional[Path] = None,
    records: Optional[List[Dict[str, Any]]] = None,
) -> List[Optional[float]]:
    """Return average peak traced memory in bytes per size; failures are ``None``."""
    averages, trial_records = _run_trials(
        function, input_sizes, repetitions, "memory"
    )
    if csv_path is not None:
        _write_csv(Path(csv_path), trial_records)
    if records is not None:
        records.extend(trial_records)
    return averages


def analyze_memory(
    function: Callable[[int], Any],
    input_sizes: Sequence[int],
    repetitions: int = 5,
    label: str = "Peak traced memory",
    output_directory: Optional[Path] = None,
    filename: str = "peak_memory",
    show: bool = True,
) -> List[Optional[float]]:
    """Measure and save a single peak-memory curve and its raw CSV trials."""
    trial_records = []
    values = measure_memory(function, input_sizes, repetitions, records=trial_records)
    directory = Path(output_directory) if output_directory else RESULTS_ROOT / "comparison"
    _save_analysis(
        {label: values},
        input_sizes,
        "memory",
        directory,
        filename,
        "Peak traced memory versus input size",
        trial_records,
        show,
    )
    return values


def _safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "analysis"


def _save_analysis(
    series: Mapping[str, Sequence[Optional[float]]],
    input_sizes: Sequence[int],
    metric: str,
    output_directory: Path,
    filename: str,
    title: str,
    records: Sequence[Mapping[str, Any]],
    show: bool,
) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    filename = _safe_filename(filename)
    _write_csv(output_directory / (filename + ".csv"), records)

    fig, axis = plt.subplots()
    has_data = False
    maximum_value = max(
        (
            value
            for values in series.values()
            for value in values
            if value is not None
        ),
        default=0,
    )
    divisor = 1
    unit = "seconds"
    if metric == "memory":
        if maximum_value >= 1024 * 1024:
            divisor, unit = 1024 * 1024, "MiB"
        elif maximum_value >= 1024:
            divisor, unit = 1024, "KiB"
        else:
            unit = "bytes"

    for label, values in series.items():
        x_values = [
            size for size, value in zip(input_sizes, values) if value is not None
        ]
        y_values = [
            value / divisor for value in values if value is not None
        ]
        if x_values:
            axis.plot(x_values, y_values, marker="o", label=label)
            has_data = True
    if has_data:
        axis.legend()
    else:
        axis.text(
            0.5,
            0.5,
            "No successful measurements; see the CSV failure records.",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
    axis.set_title(title)
    axis.set_xlabel("Input size (pixels)")
    axis.set_ylabel(
        "Execution time ({})".format(unit)
        if metric == "time"
        else "Peak traced memory ({})".format(unit)
    )
    axis.grid(True)
    fig.tight_layout()
    fig.savefig(output_directory / (filename + ".png"))
    if show:
        plt.show()
    plt.close(fig)


def compare_performance(
    functions: Mapping[str, Callable[[int], Any]],
    input_sizes: Sequence[int],
    repetitions: int = 5,
    metric: str = "time",
    output_directory: Optional[Path] = None,
    filename: str = "comparison",
    title: Optional[str] = None,
    show: bool = False,
) -> Dict[str, List[Optional[float]]]:
    """Compare multiple ``function(size)`` wrappers on one saved graph.

    Each wrapper should use an image generated before this function is called.
    Raw per-repetition results, including failures, are written beside the graph.
    """
    if metric not in ("time", "memory"):
        raise ValueError("metric must be 'time' or 'memory'")
    if not functions:
        raise ValueError("At least one function is required")
    combined_records = []
    results = {}
    for label, function in functions.items():
        trial_records = []
        if metric == "time":
            values = measure_complexity(
                function, input_sizes, repetitions, records=trial_records
            )
        else:
            values = measure_memory(
                function, input_sizes, repetitions, records=trial_records
            )
        results[label] = values
        for record in trial_records:
            combined_records.append(dict(record, algorithm=label))

    directory = (
        Path(output_directory)
        if output_directory
        else RESULTS_ROOT / "comparison"
    )
    stem = _safe_filename(filename)
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / (stem + ".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "algorithm",
                "input_size",
                "repetition",
                "value",
                "status",
                "error",
            ),
        )
        writer.writeheader()
        writer.writerows(combined_records)
    graph_title = title or (
        "Execution time comparison"
        if metric == "time"
        else "Peak traced memory comparison"
    )
    _save_graph_only(
        results,
        input_sizes,
        metric,
        directory / (stem + ".png"),
        graph_title,
        show,
    )
    return results


def _save_graph_only(
    series: Mapping[str, Sequence[Optional[float]]],
    input_sizes: Sequence[int],
    metric: str,
    graph_path: Path,
    title: str,
    show: bool,
) -> None:
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    maximum_value = max(
        (
            value
            for values in series.values()
            for value in values
            if value is not None
        ),
        default=0,
    )
    divisor = 1
    unit = "seconds"
    if metric == "memory":
        if maximum_value >= 1024 * 1024:
            divisor, unit = 1024 * 1024, "MiB"
        elif maximum_value >= 1024:
            divisor, unit = 1024, "KiB"
        else:
            unit = "bytes"
    figure, axis = plt.subplots()
    has_data = False
    for label, values in series.items():
        x_values = [
            size for size, value in zip(input_sizes, values) if value is not None
        ]
        y_values = [value / divisor for value in values if value is not None]
        if x_values:
            axis.plot(x_values, y_values, marker="o", label=label)
            has_data = True
    if has_data:
        axis.legend()
    else:
        axis.text(
            0.5,
            0.5,
            "No successful measurements; see the CSV failure records.",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
    axis.set_title(title)
    axis.set_xlabel("Input size (pixels)")
    axis.set_ylabel(
        "Execution time ({})".format(unit)
        if metric == "time"
        else "Peak traced memory ({})".format(unit)
    )
    axis.grid(True)
    figure.tight_layout()
    figure.savefig(graph_path)
    if show:
        plt.show()
    plt.close(figure)


def run_algorithm_experiments(
    functions: Mapping[str, Callable[[Any, int], Any]],
    algorithm_name: str,
    image_loader: Callable[..., Any],
    validator: Callable[..., bool],
    image_sizes: Sequence[Tuple[int, int]] = IMAGE_SIZES,
    densities: Sequence[float] = DENSITIES,
    patterns: Sequence[str] = PATTERNS,
    connectivity_values: Sequence[int] = CONNECTIVITY_VALUES,
    seeds: Sequence[int] = RANDOM_SEEDS,
    component_counts: Sequence[int] = COMPONENT_COUNTS,
    repetitions: int = REPETITIONS,
    show_graphs: bool = False,
) -> None:
    """Run one pair's baseline/optimized studies without importing other pairs.

    Every image is loaded from the saved dataset before the first measurement.
    A small preflight test excludes still-unimplemented or incorrect versions
    without creating success-shaped benchmark data.
    """
    import numpy as np

    from image_generator import calculate_density

    if not image_sizes:
        raise ValueError("At least one image size is required")
    if not connectivity_values or any(
        connectivity not in (4, 8) for connectivity in connectivity_values
    ):
        raise ValueError("connectivity_values must contain 4 and/or 8")
    if not patterns or not densities or not seeds:
        raise ValueError("patterns, densities, and seeds must not be empty")
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    areas = [height * width for height, width in image_sizes]
    if len(set(areas)) != len(areas):
        raise ValueError("image_sizes must have unique total pixel counts")
    if not functions:
        raise ValueError("At least one algorithm version is required")

    cases = []
    for pattern in patterns:
        counts = (None,) if pattern == "random" else tuple(component_counts)
        for density in densities:
            for seed in seeds:
                for component_count in counts:
                    cases.append((pattern, density, seed, component_count))
    if not cases:
        raise ValueError("The selected parameters produce no experiment cases")

    images = {}
    try:
        for height, width in image_sizes:
            for pattern, density, seed, component_count in cases:
                options = {}
                if component_count is not None:
                    options["component_count"] = component_count
                image = image_loader(
                    height,
                    width,
                    density=density,
                    pattern=pattern,
                    seed=seed,
                    **options
                )
                images[
                    (height * width, pattern, density, seed, component_count)
                ] = image
    except FileNotFoundError as error:
        print(error)
        return

    output_directory = RESULTS_ROOT / algorithm_name
    eligible_by_connectivity = {}
    for connectivity in connectivity_values:
        eligible = {}
        for label, function in functions.items():
            height, width = image_sizes[0]
            pattern, density, seed, component_count = cases[0]
            image = images[
                (height * width, pattern, density, seed, component_count)
            ]
            try:
                test_image = image.copy()
                labels, count = function(test_image, connectivity)
                if not validator(image, labels, connectivity, count):
                    raise ValueError("validator rejected the output")
                if not np.array_equal(image, test_image):
                    raise ValueError("algorithm modified the input image")
            except NotImplementedError as error:
                print("{} is unfinished: {}".format(label, error))
            except Exception as error:
                print(
                    "{} failed its preflight for {}-connectivity: {}: {}".format(
                        label, connectivity, type(error).__name__, error
                    )
                )
            else:
                eligible[label] = function
        eligible_by_connectivity[connectivity] = eligible

    if not any(eligible_by_connectivity.values()):
        print(
            "No implemented algorithm version passed preflight; "
            "no experimental results or graphs were generated."
        )
        return

    for pattern, density, seed, component_count in cases:
        input_images = {
            area: images[(area, pattern, density, seed, component_count)]
            for area in areas
        }
        for image in input_images.values():
            image.flags.writeable = False
        wrappers = {}
        for connectivity, eligible in eligible_by_connectivity.items():
            for label, function in eligible.items():
                curve_label = "{} ({}-connectivity)".format(label, connectivity)
                wrappers[curve_label] = (
                    lambda size, selected=function, data=input_images, rule=connectivity:
                    selected(data[size], rule)
                )
        if not wrappers:
            continue

        count_text = (
            "components_{}".format(component_count)
            if component_count is not None
            else "components_unspecified"
        )
        stem = "{}_{}_density_{}_{}_seed_{}".format(
            algorithm_name,
            pattern,
            str(density).replace(".", "-"),
            count_text,
            seed,
        )
        title = "{}: {}, density {}, {}, 4/8-connectivity".format(
            algorithm_name, pattern, density, count_text
        )
        compare_performance(
            wrappers,
            areas,
            repetitions,
            metric="time",
            output_directory=output_directory,
            filename=stem + "_time",
            title=title + " (execution time)",
            show=show_graphs,
        )
        compare_performance(
            wrappers,
            areas,
            repetitions,
            metric="memory",
            output_directory=output_directory,
            filename=stem + "_memory",
            title=title + " (peak traced memory)",
            show=show_graphs,
        )
        actual_density = calculate_density(input_images[areas[0]])
        print(
            "Experiment: pattern={}, actual density={:.4f}, seed={}, "
            "component_count={}".format(pattern, actual_density, seed, component_count)
        )
