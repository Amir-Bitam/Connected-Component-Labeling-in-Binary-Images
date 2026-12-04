"""Command-line entry point for running and comparing the CCL algorithms."""

import argparse
from pathlib import Path

from complexity import DENSITIES, IMAGE_SIZES, RANDOM_SEEDS, REPETITIONS, compare_performance
from dfs_iterative import dfs_iterative, dfs_iterative_optimized
from dfs_recursive import dfs_recursive, dfs_recursive_optimized
from image_generator import (
    display_comparison,
    generate_image,
    load_image_from_dataset,
)
from union_find import union_find, union_find_optimized
from validator import validate


ALGORITHMS = {
    "dfs_iterative": {
        "baseline": dfs_iterative,
        "optimized": dfs_iterative_optimized,
    },
    "dfs_recursive": {
        "baseline": dfs_recursive,
        "optimized": dfs_recursive_optimized,
    },
    "union_find": {
        "baseline": union_find,
        "optimized": union_find_optimized,
    },
}


def _check_algorithm(function, image, connectivity):
    """Run a small check outside measurement and return a clear readiness state."""
    test_image = image.copy()
    try:
        labels, count = function(test_image, connectivity)
    except NotImplementedError as error:
        return False, "unfinished ({})".format(error)
    except Exception as error:
        return False, "preflight failed ({}: {})".format(
            type(error).__name__, error
        )
    if not validate(image, labels, connectivity, count):
        return False, "preflight failed (validator rejected the output)"
    if not (test_image == image).all():
        return False, "preflight failed (algorithm modified the input image)"
    return True, "ready"


def _selected_component_size(args):
    if args.path_length is not None and args.component_size is not None:
        raise ValueError("Choose --path-length or --component-size, not both")
    if args.path_length is not None:
        return args.path_length
    if args.component_size is not None:
        return tuple(args.component_size)
    return None


def _run_one(args):
    try:
        image = load_image_from_dataset(
            args.height,
            args.width,
            density=args.density,
            pattern=args.pattern,
            seed=args.seed,
            component_count=args.component_count,
            component_size=_selected_component_size(args),
        )
    except FileNotFoundError as error:
        print(error)
        return
    function = ALGORITHMS[args.algorithm][args.version]
    try:
        labels, count = function(image, args.connectivity)
    except NotImplementedError as error:
        print("{} {} is unfinished: {}".format(args.algorithm, args.version, error))
        return
    if not validate(image, labels, args.connectivity, count):
        print("Validation failed: the algorithm output is not a valid labeling.")
        return
    print(
        "{} {}: {} component(s), actual foreground density {:.4f}".format(
            args.algorithm, args.version, count, image.sum() / image.size
        )
    )
    if args.show:
        display_comparison(image, labels)


def _run_comparison(args):
    component_size = _selected_component_size(args)
    image_sizes = IMAGE_SIZES
    pixel_counts = [height * width for height, width in image_sizes]
    if len(set(pixel_counts)) != len(pixel_counts):
        raise ValueError("IMAGE_SIZES must have unique total pixel counts")

    try:
        images = {
            height * width: load_image_from_dataset(
                height,
                width,
                density=args.density,
                pattern=args.pattern,
                seed=args.seed,
                component_count=args.component_count,
                component_size=component_size,
            )
            for height, width in image_sizes
        }
    except FileNotFoundError as error:
        print(error)
        return

    wrappers = {}
    for connectivity in (4, 8):
        for algorithm_name, versions in ALGORITHMS.items():
            for version_name in ("baseline", "optimized"):
                label = "{} ({})".format(algorithm_name, version_name)
                ready, message = _check_algorithm(
                    versions[version_name], images[pixel_counts[0]], connectivity
                )
                if ready:
                    curve_label = "{} ({}-connectivity)".format(label, connectivity)
                    wrappers[curve_label] = (
                        lambda size, selected=versions[version_name],
                        data=images, rule=connectivity: selected(data[size], rule)
                    )
                else:
                    print("{}: {}".format(label, message))

    if not wrappers:
        print("No implementations passed preflight; no graphs were generated.")
        return

    for image in images.values():
        image.flags.writeable = False
    title = "{} pattern, density {}, 4/8-connectivity".format(
        args.pattern, args.density
    )
    stem = "{}_density_{}".format(
        args.pattern, str(args.density).replace(".", "-")
    )
    output_directory = Path(__file__).resolve().parent / "results" / "comparison"
    compare_performance(
        wrappers,
        pixel_counts,
        repetitions=REPETITIONS,
        metric="time",
        output_directory=output_directory,
        filename=stem + "_time",
        title=title + " (execution time)",
        show=args.show,
    )
    compare_performance(
        wrappers,
        pixel_counts,
        repetitions=REPETITIONS,
        metric="memory",
        output_directory=output_directory,
        filename=stem + "_memory",
        title=title + " (peak traced memory)",
        show=args.show,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("status", "run", "compare"), default="status")
    parser.add_argument("--algorithm", choices=tuple(ALGORITHMS), default="dfs_iterative")
    parser.add_argument("--version", choices=("baseline", "optimized"), default="baseline")
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--density", type=float, default=DENSITIES[0])
    parser.add_argument(
        "--pattern",
        choices=(
            "random",
            "isolated_pixels",
            "large_regions",
            "checkerboard",
            "geometric_shapes",
            "long_paths",
            "empty",
            "full",
        ),
        default="random",
    )
    parser.add_argument("--component-count", type=int)
    parser.add_argument(
        "--component-size",
        type=int,
        nargs=2,
        metavar=("HEIGHT", "WIDTH"),
    )
    parser.add_argument("--path-length", type=int)
    parser.add_argument("--connectivity", type=int, choices=(4, 8), default=4)
    parser.add_argument("--seed", type=int, default=RANDOM_SEEDS[0])
    parser.add_argument("--show", action="store_true", help="Display the labeled image or graphs.")
    args = parser.parse_args()

    if args.mode == "run":
        _run_one(args)
    elif args.mode == "compare":
        _run_comparison(args)
    else:
        sample = generate_image(3, 3, pattern="checkerboard", seed=args.seed)
        for algorithm_name, versions in ALGORITHMS.items():
            for version_name, function in versions.items():
                ready, message = _check_algorithm(function, sample, 4)
                print("{} {}: {}".format(algorithm_name, version_name, message))


if __name__ == "__main__":
    main()
