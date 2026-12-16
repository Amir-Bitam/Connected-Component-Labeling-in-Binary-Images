"""Simple timing, memory, plotting, and experiment helpers for CCL."""

import csv
import datetime
import time
import tracemalloc
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT_ROOT / "results"

IMAGE_SIZES = [(32, 32), (64, 64), (128, 128)]
DENSITIES = [0.2, 0.7]
RANDOM_SEEDS = [42]
REPETITIONS = 5
CONNECTIVITY_VALUES = [4, 8]
PATTERNS = [
    "random",
    "isolated_pixels",
    "large_regions",
    "checkerboard",
    "geometric_shapes",
    "long_paths",
    "empty",
    "full",
]
COMPONENT_COUNTS = [1, 8]


def save_csv(path, rows):
    """Write a list of dictionaries to a CSV file."""
    if not rows:
        return

    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _unique_stem(directory, filename):
    """Choose a filename that does not replace an earlier experiment."""
    stem = Path(filename).name.replace(" ", "_")
    if stem.lower().endswith((".csv", ".png")):
        stem = stem[:-4]
    candidate = stem
    number = 2
    while (directory / (candidate + ".csv")).exists() or (
        directory / (candidate + ".png")
    ).exists():
        candidate = "{}_{}".format(stem, number)
        number += 1
    return candidate


def _measure(function, input_sizes, repetitions, metric):
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")

    averages = []
    records = []
    for size in input_sizes:
        measurements = []
        failed = False

        for repetition in range(1, repetitions + 1):
            try:
                if metric == "time":
                    start = time.perf_counter()
                    function(size)
                    value = time.perf_counter() - start
                else:
                    if tracemalloc.is_tracing():
                        raise RuntimeError("tracemalloc is already running")
                    tracemalloc.start()
                    try:
                        function(size)
                        value = tracemalloc.get_traced_memory()[1]
                    finally:
                        tracemalloc.stop()
                measurements.append(value)
                status = "success"
                error = ""
            except Exception as exception:
                failed = True
                status = "failed"
                error = "{}: {}".format(type(exception).__name__, exception)
                print(
                    "Failed {} measurement at {}: {}".format(
                        metric, size, error
                    )
                )

            records.append(
                {
                    "input_size": size,
                    "repetition": repetition,
                    "metric": metric,
                    "value": measurements[-1] if status == "success" else "",
                    "status": status,
                    "error": error,
                }
            )

        average = None
        if not failed and measurements:
            average = sum(measurements) / len(measurements)
        averages.append(average)

    return averages, records


def measure_complexity(
    function, input_sizes, repetitions=5, csv_path=None, records=None
):
    """Return average execution time for each input size."""
    averages, trials = _measure(function, input_sizes, repetitions, "time")
    if records is not None:
        records.extend(trials)
    if csv_path:
        save_csv(csv_path, trials)
    return averages


def measure_memory(
    function, input_sizes, repetitions=5, csv_path=None, records=None
):
    """Return average peak traced memory, in bytes, for each input size."""
    averages, trials = _measure(function, input_sizes, repetitions, "memory")
    if records is not None:
        records.extend(trials)
    if csv_path:
        save_csv(csv_path, trials)
    return averages


def _plot_results(series, input_sizes, metric, path, title, x_label, show):
    if metric == "time":
        divisor = 1
        unit = "seconds"
        y_label = "Execution time (seconds)"
    else:
        maximum = 0
        for values in series.values():
            for value in values:
                if value is not None:
                    maximum = max(maximum, value)
        if maximum >= 1024 * 1024:
            divisor = 1024 * 1024
            unit = "MiB"
        elif maximum >= 1024:
            divisor = 1024
            unit = "KiB"
        else:
            divisor = 1
            unit = "bytes"
        y_label = "Peak traced memory ({})".format(unit)

    figure, axis = plt.subplots(figsize=(9, 5))
    for label, values in series.items():
        x_values = []
        y_values = []
        for index, value in enumerate(values):
            if value is not None:
                x_values.append(input_sizes[index])
                y_values.append(value / divisor)
        if x_values:
            axis.plot(x_values, y_values, marker="o", label=label)

    if not any(value is not None for values in series.values() for value in values):
        axis.text(0.5, 0.5, "No successful measurements", ha="center")

    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.grid(True, linestyle="--", alpha=0.5)
    if any(value is not None for values in series.values() for value in values):
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(figure)


def _save_results(
    series,
    input_sizes,
    metric,
    records,
    output_directory,
    filename,
    title,
    x_label,
    show,
):
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    stem = _unique_stem(output_directory, filename)
    save_csv(output_directory / (stem + ".csv"), records)
    _plot_results(
        series,
        input_sizes,
        metric,
        output_directory / (stem + ".png"),
        title,
        x_label,
        show,
    )
    return stem


def _analyze(function, input_sizes, repetitions, label, directory, filename,
             show, metric):
    records = []
    measure = measure_complexity if metric == "time" else measure_memory
    values = measure(function, input_sizes, repetitions, records=records)
    title = "Execution time analysis" if metric == "time" else "Peak memory analysis"
    _save_results(
        {label or function.__name__: values}, input_sizes, metric, records,
        directory or RESULTS_ROOT, filename, title, "Input size", show
    )
    return values


def analyze_complexity(
    function, input_sizes, repetitions=5, label=None, output_directory=None,
    filename="time_analysis", show=True
):
    """Measure and plot one function's execution time."""
    return _analyze(function, input_sizes, repetitions, label, output_directory,
                    filename, show, "time")


def analyze_memory(
    function, input_sizes, repetitions=5, label=None, output_directory=None,
    filename="memory_analysis", show=True
):
    """Measure and plot one function's peak traced memory."""
    return _analyze(function, input_sizes, repetitions, label, output_directory,
                    filename, show, "memory")


def compare_performance(
    functions,
    input_sizes,
    repetitions=5,
    metric="time",
    output_directory=None,
    filename="comparison",
    title=None,
    show=False,
    case_metadata=None,
    x_label="Input size",
):
    """Measure and plot several functions on the same input sizes."""
    if metric not in ("time", "memory"):
        raise ValueError("metric must be 'time' or 'memory'")

    results = {}
    records = []
    for label, function in functions.items():
        trials = []
        if metric == "time":
            values = measure_complexity(
                function, input_sizes, repetitions, records=trials
            )
        else:
            values = measure_memory(
                function, input_sizes, repetitions, records=trials
            )

        results[label] = values
        for row in trials:
            row["algorithm"] = label
            if case_metadata and row["input_size"] in case_metadata:
                row.update(case_metadata[row["input_size"]])
            records.append(row)

    directory = output_directory or RESULTS_ROOT
    _save_results(
        results,
        input_sizes,
        metric,
        records,
        directory,
        filename,
        title or "Algorithm comparison",
        x_label,
        show,
    )
    return results


def _check_algorithm(function, image, connectivity, validator):
    test_image = image.copy()
    try:
        labels, count = function(test_image, connectivity)
        if not (test_image == image).all():
            return "input_modified", "algorithm changed its input"
        if not validator(image, labels, connectivity, count):
            return "invalid_output", "validator rejected the output"
        return "passed", ""
    except RecursionError as error:
        status = "RecursionError"
        message = str(error)
    except Exception as error:
        status = "failed"
        message = "{}: {}".format(type(error).__name__, error)

    if not (test_image == image).all():
        return "input_modified", "algorithm changed its input"
    return status, message


def run_algorithm_experiments(
    functions, algorithm_name, image_loader, validator, image_sizes=None,
    densities=None, patterns=None, connectivity_values=None, seeds=None,
    component_counts=None, repetitions=REPETITIONS, show_graphs=False
):
    """Run separate time and memory experiments for the supplied functions."""
    from image_generator import calculate_density

    image_sizes = IMAGE_SIZES if image_sizes is None else image_sizes
    densities = DENSITIES if densities is None else densities
    patterns = PATTERNS if patterns is None else patterns
    connectivity_values = (
        CONNECTIVITY_VALUES if connectivity_values is None else connectivity_values
    )
    seeds = RANDOM_SEEDS if seeds is None else seeds
    repetitions = REPETITIONS if repetitions is None else repetitions
    component_counts = COMPONENT_COUNTS if component_counts is None else component_counts
    if not functions or repetitions < 1 or not image_sizes or not densities or not seeds:
        raise ValueError("functions, inputs, and positive repetitions are required")

    configurations = []
    for pattern in patterns:
        if pattern == "random":
            configurations.extend((pattern, density, None) for density in densities)
        elif pattern == "isolated_pixels":
            configurations.extend((pattern, density, None) for density in densities)
            configurations.extend((pattern, None, count) for count in component_counts)
        elif pattern == "checkerboard":
            configurations.append((pattern, None, None))
            configurations.extend((pattern, None, count) for count in component_counts)
        elif pattern in ("empty", "full"):
            configurations.append((pattern, None, None))
        else:
            counts = component_counts or [None]
            configurations.extend((pattern, None, count) for count in counts)

    output_directory = RESULTS_ROOT / algorithm_name
    run_id = datetime.datetime.now().strftime("%Y%m%d%H%M%S")

    for pattern, density, count in configurations:
        for seed in seeds:
            images = {}
            metadata = {}
            try:
                for height, width in image_sizes:
                    image = image_loader(
                        height, width, pattern=pattern,
                        density=density if density is not None else 0.3,
                        seed=seed, component_count=count
                    )
                    image.flags.writeable = False
                    size = height * width
                    images[size] = image
                    metadata[size] = {
                        "pattern": pattern,
                        "target_density": density if density is not None else "",
                        "actual_density": calculate_density(image),
                        "component_count": count if count is not None else "",
                        "seed": seed,
                    }
            except FileNotFoundError as error:
                print("Missing experiment image: {}".format(error))
                continue

            statuses = {}
            preflight = []
            for connectivity in connectivity_values:
                for label, function in functions.items():
                    usable = True
                    for size, image in images.items():
                        status, error = _check_algorithm(
                            function, image, connectivity, validator
                        )
                        if status not in ("passed", "RecursionError"):
                            usable = False
                        row = dict(metadata[size])
                        row.update({
                            "input_size": size, "algorithm": label,
                            "connectivity": connectivity, "status": status,
                            "error": error,
                        })
                        preflight.append(row)
                    statuses[(label, connectivity)] = usable

            prefix = "{}_{}_{}_{}_{}_{}".format(
                algorithm_name, pattern,
                density if density is not None else "NA",
                count if count is not None else "NA",
                "seed{}".format(seed), "rep{}_{}".format(repetitions, run_id)
            )
            preflight_path = output_directory / (
                _unique_stem(output_directory, prefix + "_preflight") + ".csv"
            )
            save_csv(preflight_path, preflight)

            for connectivity in connectivity_values:
                wrappers = {}
                for label, function in functions.items():
                    if not statuses[(label, connectivity)]:
                        continue

                    def run(size, selected=function, data=images, rule=connectivity):
                        return selected(data[size], rule)

                    wrappers["{} ({}-connectivity)".format(label, connectivity)] = run
                if not wrappers:
                    continue
                for metric in ("time", "memory"):
                    compare_performance(
                        wrappers, list(images), repetitions, metric,
                        output_directory,
                        "{}_conn{}_{}".format(prefix, connectivity, metric),
                        "{} {} ({}-connectivity)".format(
                            algorithm_name, metric, connectivity
                        ),
                        show=show_graphs,
                        case_metadata=metadata,
                        x_label="Image size (pixels)",
                    )
