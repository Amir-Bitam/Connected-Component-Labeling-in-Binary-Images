"""Validate and compare the six connected-component labeling implementations."""

import argparse
import datetime
import os
import platform
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from complexity import (
    COMPONENT_COUNTS,
    CONNECTIVITY_VALUES,
    DENSITIES,
    IMAGE_SIZES,
    PATTERNS,
    RANDOM_SEEDS,
    REPETITIONS,
    compare_performance,
    save_csv,
)
from dfs_iterative import dfs_iterative, dfs_iterative_optimized
from dfs_recursive import dfs_recursive, dfs_recursive_optimized
from image_generator import (
    calculate_density,
    display_comparison,
    image_dataset_path,
    load_image_from_dataset,
)
from union_find import union_find, union_find_optimized
from validator import validate


ALGORITHMS = {
    "dfs_iterative": (dfs_iterative, dfs_iterative_optimized),
    "dfs_recursive": (dfs_recursive, dfs_recursive_optimized),
    "union_find": (union_find, union_find_optimized),
}


def _load_case(height, width, pattern, seed, density=None, component_count=None):
    stored_density = density if density is not None else 0.3
    image = load_image_from_dataset(
        height, width, stored_density, pattern, seed, component_count
    )
    path = image_dataset_path(
        height, width, stored_density, pattern, seed, component_count
    )
    actual_density = calculate_density(image)
    image.flags.writeable = False
    return {
        "image": image,
        "metadata": {
            "height": height,
            "width": width,
            "pattern": pattern,
            "target_density": density if density is not None else "",
            "actual_density": actual_density,
            "component_count_requested": (
                component_count if component_count is not None else ""
            ),
            "seed": seed,
            "image_file": path.name,
        },
    }


def build_studies(seed=RANDOM_SEEDS[0]):
    """Load every study image before starting measurements."""
    studies = {name: [] for name in ("resolution", "density", "components", "patterns")}
    density = DENSITIES[0]
    largest_height, largest_width = IMAGE_SIZES[-1]

    for height, width in IMAGE_SIZES:
        case = _load_case(height, width, "random", seed, density)
        case["x"], case["label"] = height * width, "{}x{}".format(height, width)
        studies["resolution"].append(case)

    for density in DENSITIES:
        case = _load_case(largest_height, largest_width, "random", seed, density)
        case["x"] = case["metadata"]["actual_density"]
        case["label"] = "density {:.4f}".format(case["x"])
        studies["density"].append(case)

    for count in COMPONENT_COUNTS:
        case = _load_case(64, 64, "large_regions", seed, component_count=count)
        case["x"], case["label"] = count, "{} components".format(count)
        studies["components"].append(case)

    pattern_cases = [
        ("random", DENSITIES[0], None),
        ("isolated_pixels", DENSITIES[0], None),
        ("large_regions", None, COMPONENT_COUNTS[-1]),
        ("checkerboard", None, None),
        ("geometric_shapes", None, COMPONENT_COUNTS[-1]),
        ("long_paths", None, COMPONENT_COUNTS[-1]),
        ("empty", None, None),
        ("full", None, None),
    ]
    for pattern, density, count in pattern_cases:
        case = _load_case(64, 64, pattern, seed, density, count)
        case["x"] = "{} (rho={:.4f})".format(
            pattern, case["metadata"]["actual_density"]
        )
        case["label"] = case["x"]
        studies["patterns"].append(case)
    return studies


def _preflight(function, image, connectivity):
    test_image = image.copy()
    try:
        labels, count = function(test_image, connectivity)
        if not (test_image == image).all():
            return "input_modified", "algorithm changed its input"
        if not validate(image, labels, connectivity, count):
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


def _write_environment(directory, run_id, seed, repetitions):
    path = directory / "environment_{}.txt".format(run_id)
    with path.open("w", encoding="utf-8") as file:
        file.write("Platform: {}\n".format(platform.platform()))
        file.write("Processor: {}\n".format(platform.processor() or "unknown"))
        file.write("Logical CPUs: {}\n".format(os.cpu_count()))
        file.write("Python: {}\n".format(sys.version.split()[0]))
        file.write("NumPy: {}\n".format(np.__version__))
        file.write("Matplotlib: {}\n".format(matplotlib.__version__))
        file.write("Seed: {}\nRepetitions: {}\n".format(seed, repetitions))


def _result(results, label, index):
    values = results.get(label)
    return values[index] if values is not None and index < len(values) else None


def compare_study(
    name, cases, output_directory, run_id, repetitions=REPETITIONS,
    connectivities=None, show=False
):
    """Validate all cases, then save baseline and optimized comparisons."""
    connectivities = CONNECTIVITY_VALUES if connectivities is None else connectivities
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    checks, preflight = {}, []

    for index, case in enumerate(cases):
        for connectivity in connectivities:
            for algorithm, versions in ALGORITHMS.items():
                for version, function in zip(("baseline", "optimized"), versions):
                    status, error = _preflight(function, case["image"], connectivity)
                    checks[(index, algorithm, version, connectivity)] = status
                    row = dict(case["metadata"])
                    row.update({
                        "case": case["label"], "algorithm": algorithm,
                        "version": version, "connectivity": connectivity,
                        "status": status, "error": error,
                    })
                    preflight.append(row)

    save_csv(output_directory / "{}_{}_preflight.csv".format(name, run_id), preflight)
    x_values = [case["x"] for case in cases]
    metadata = {
        case["x"]: dict(case["metadata"], case=case["label"]) for case in cases
    }
    results = {}

    for version_index, version in enumerate(("baseline", "optimized")):
        for metric in ("time", "memory"):
            functions = {}
            for algorithm, versions in ALGORITHMS.items():
                function = versions[version_index]
                for connectivity in connectivities:
                    if not all(
                        checks[(i, algorithm, version, connectivity)]
                        in ("passed", "RecursionError")
                        for i in range(len(cases))
                    ):
                        continue
                    images = {case["x"]: case["image"] for case in cases}

                    def run(size, selected=function, data=images, rule=connectivity):
                        return selected(data[size], rule)

                    label = "{} ({}-connectivity)".format(algorithm, connectivity)
                    functions[label] = run
            if functions:
                results[(version, metric)] = compare_performance(
                    functions, x_values, repetitions, metric, output_directory,
                    "{}_{}_{}_{}_{}".format(name, version, metric, run_id, repetitions),
                    "{}: {} {}, all connectivities".format(
                        name.replace("_", " ").title(), version, metric
                    ),
                    show=show, case_metadata=metadata,
                    x_label={
                        "resolution": "Image size (pixels)",
                        "density": "Actual foreground density",
                        "components": "Requested component count",
                        "patterns": "Pattern (actual foreground density)",
                    }.get(name, "Case"),
                )

    summary = []
    for index, case in enumerate(cases):
        for algorithm in ALGORITHMS:
            for connectivity in connectivities:
                label = "{} ({}-connectivity)".format(algorithm, connectivity)
                base_time = _result(results.get(("baseline", "time"), {}), label, index)
                fast_time = _result(results.get(("optimized", "time"), {}), label, index)
                base_memory = _result(results.get(("baseline", "memory"), {}), label, index)
                fast_memory = _result(results.get(("optimized", "memory"), {}), label, index)
                row = dict(case["metadata"])
                row.update({
                    "case": case["label"], "algorithm": algorithm,
                    "connectivity": connectivity,
                    "baseline_status": checks[(index, algorithm, "baseline", connectivity)],
                    "optimized_status": checks[(index, algorithm, "optimized", connectivity)],
                    "baseline_time_seconds": base_time if base_time is not None else "",
                    "optimized_time_seconds": fast_time if fast_time is not None else "",
                    "speedup": (
                        base_time / fast_time
                        if base_time is not None and fast_time not in (None, 0)
                        else ""
                    ),
                    "baseline_peak_bytes": base_memory if base_memory is not None else "",
                    "optimized_peak_bytes": fast_memory if fast_memory is not None else "",
                    "memory_difference_bytes": (
                        fast_memory - base_memory
                        if fast_memory is not None and base_memory is not None
                        else ""
                    ),
                })
                summary.append(row)

    save_csv(output_directory / "{}_{}_optimization.csv".format(name, run_id), summary)
    print("Saved {} comparison to {}".format(name, output_directory))
    return results


def _label_image(function, image, connectivities):
    results = []
    for connectivity in connectivities:
        working_image = image.copy()
        labels, count = function(working_image, connectivity)
        if not np.array_equal(working_image, image):
            raise ValueError("algorithm modified the input image")
        if not validate(image, labels, connectivity, count):
            raise ValueError("validator rejected the {}-connectivity output".format(
                connectivity
            ))
        results.append((connectivity, labels, count))
    return results


def _new_image_path(path):
    path = Path(path)
    if not path.suffix:
        path = path.with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate, number = path, 2
    while candidate.exists():
        candidate = path.with_name("{}_{}{}".format(
            path.stem, number, path.suffix
        ))
        number += 1
    return candidate


def _make_labeled_figure(image, results, title, save_path=None, show=False):
    if not results:
        raise ValueError("at least one labeling result is required")
    figure, axes = plt.subplots(1, len(results) + 1,
                                figsize=(5 * (len(results) + 1), 5))
    axes = np.atleast_1d(axes)
    for index, (connectivity, labels, count) in enumerate(results):
        display_comparison(
            image,
            labels,
            "Binary image",
            "{}-connectivity: {} components".format(connectivity, count),
            axes=(axes[0], axes[index + 1]),
            show=False,
        )
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    saved_path = None
    if save_path is not None:
        saved_path = _new_image_path(save_path)
        figure.savefig(saved_path, dpi=160)
    if show:
        plt.show()
    plt.close(figure)
    return saved_path


def run_individual(
    algorithm, version, pattern, height, width, density, seed, component_count,
    connectivities, show=False, save_path=None
):
    function = ALGORITHMS[algorithm][0 if version == "baseline" else 1]
    try:
        case = _load_case(height, width, pattern, seed, density, component_count)
        image = case["image"]
        results = _label_image(function, image, connectivities)
    except (FileNotFoundError, NotImplementedError, RecursionError, ValueError) as error:
        print("Could not run {} {}: {}".format(algorithm, version, error))
        return None

    for connectivity, _labels, count in results:
        print("{} {} ({}-connectivity): {} components".format(
            algorithm, version, connectivity, count
        ))
    if show or save_path is not None:
        return _make_labeled_figure(
            image,
            results,
            "{} {} - {} (actual density {:.4f})".format(
                algorithm, version, pattern, case["metadata"]["actual_density"]
            ),
            save_path,
            show,
        )
    return None


def generate_representative_visualizations(output_directory=None):
    if output_directory is None:
        output_directory = (
            Path(__file__).resolve().parent / "results" / "visualization"
        )
    output_directory = Path(output_directory)
    examples = [
        ("random", DENSITIES[0], None),
        ("large_regions", None, COMPONENT_COUNTS[-1]),
        ("checkerboard", None, None),
    ]
    saved_paths = []
    for pattern, density, count in examples:
        case = _load_case(64, 64, pattern, RANDOM_SEEDS[0], density, count)
        results = _label_image(
            union_find_optimized, case["image"], CONNECTIVITY_VALUES
        )
        density_token = str(case["metadata"]["actual_density"]).replace(".", "p")
        stem = "representative_{}_rho{}_{}".format(
            pattern, density_token, case["metadata"]["seed"]
        )
        if count is not None:
            stem += "_count{}".format(count)
        path = _make_labeled_figure(
            case["image"],
            results,
            "Union-Find optimized - {} (actual density {:.4f})".format(
                pattern, case["metadata"]["actual_density"]
            ),
            output_directory / (stem + ".png"),
        )
        saved_paths.append(path)
    return saved_paths


def run_comparison(study="all", seed=RANDOM_SEEDS[0], repetitions=REPETITIONS,
                   output_directory=None, show=False):
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")
    studies = build_studies(seed)
    selected = list(studies) if study == "all" else [study]
    if any(name not in studies for name in selected):
        raise ValueError("Unknown study: {}".format(study))
    directory = Path(output_directory or (
        Path(__file__).resolve().parent / "results" / "comparison" / "final"
    ))
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S%f")
    run_id = "seed{}_rep{}_{}".format(seed, repetitions, timestamp)
    _write_environment(directory, run_id, seed, repetitions)
    for name in selected:
        compare_study(name, studies[name], directory, run_id, repetitions, show=show)


def main():
    parser = argparse.ArgumentParser(description="Run or compare CCL algorithms.")
    parser.add_argument("--mode", choices=("compare", "run", "visualize"),
                        default="compare")
    parser.add_argument("--study", choices=("all", "resolution", "density",
                        "components", "patterns"), default="all")
    parser.add_argument("--seed", type=int, default=RANDOM_SEEDS[0])
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--save-image", nargs="?", const="auto")
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="union_find")
    parser.add_argument("--version", choices=("baseline", "optimized"),
                        default="optimized")
    parser.add_argument("--connectivity", choices=("4", "8", "both"),
                        default="both")
    parser.add_argument("--pattern", choices=PATTERNS, default="random")
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--density", type=float, default=DENSITIES[0])
    parser.add_argument("--component-count", type=int)
    args = parser.parse_args()
    if args.mode == "run":
        connectivities = (
            CONNECTIVITY_VALUES if args.connectivity == "both"
            else [int(args.connectivity)]
        )
        save_path = None
        if args.save_image == "auto":
            directory = args.output_directory or (
                Path(__file__).resolve().parent / "results" / "visualization"
            )
            density_token = (
                str(args.density).replace(".", "p")
                if args.pattern in ("random", "isolated_pixels")
                else "na"
            )
            filename = "{}_{}_{}x{}_d{}_c{}_seed{}_conn{}.png".format(
                args.algorithm, args.pattern, args.height, args.width,
                density_token, args.component_count or "default", args.seed,
                "-".join(map(str, connectivities))
            )
            save_path = directory / filename
        elif args.save_image:
            save_path = Path(args.save_image)
        run_individual(
            args.algorithm, args.version, args.pattern, args.height, args.width,
            args.density, args.seed, args.component_count, connectivities,
            args.show, save_path
        )
    elif args.mode == "visualize":
        for path in generate_representative_visualizations(args.output_directory):
            print("Saved {}".format(path))
    else:
        run_comparison(
            args.study, args.seed, args.repetitions,
            args.output_directory, args.show
        )


if __name__ == "__main__":
    main()
