"""Pair 3 : analyse étendue du CCL Union-Find.

Ne modifie aucun fichier commun : les images sont générées en mémoire (graine
fixe) et les résultats écrits uniquement dans results/union_find/extended/.

    python union_find_analysis.py --quick   # vérification rapide
    python union_find_analysis.py           # mesures pour le rapport
"""
import argparse
import csv
import gc
import platform
import statistics
import time
import tracemalloc
from functools import partial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from image_generator import generate_image
from union_find import union_find, union_find_optimized, union_find_variant
from validator import validate

OUT = Path(__file__).resolve().parent / "results" / "union_find" / "extended"
SEED = 42
MAIN = {"Baseline": union_find, "Optimisé": union_find_optimized}
ABLATION = {
    "Baseline": union_find,
    "Path compression": partial(union_find_variant, path_compression=True),
    "Union by size": partial(union_find_variant, union_by_size=True),
    "PC + size": partial(union_find_variant, path_compression=True,
                         union_by_size=True),
    "Optimisé": union_find_optimized,
}
PATTERNS = ("random", "isolated_pixels", "large_regions", "geometric_shapes",
            "long_paths", "checkerboard", "empty", "full", "comb")


def make_image(h, w, pattern="random", density=0.5, count=None):
    if pattern == "comb":  # dents verticales reliées en bas : beaucoup d'unions
        image = np.zeros((h, w), dtype=np.uint8)
        image[:, ::2] = 1
        image[-1, :] = 1
        return image
    if count is None and pattern in ("large_regions", "geometric_shapes",
                                     "long_paths"):
        count = 8 if min(h, w) >= 32 else 1
    return generate_image(h, w, density=density, pattern=pattern, seed=SEED,
                          component_count=count)


def check_correctness():
    cases = 0
    for h, w in ((1, 1), (1, 17), (17, 1), (16, 16), (33, 47)):
        images = []
        for pattern in ("random", "checkerboard", "empty", "full", "comb"):
            densities = (0.1, 0.5, 0.9) if pattern == "random" else (0.5,)
            images += [make_image(h, w, pattern, d) for d in densities]
        for image in images:
            image.flags.writeable = False  # toute modification lèverait une erreur
            for conn in (4, 8):
                counts = set()
                for name, function in ABLATION.items():
                    labels, count = function(image, connectivity=conn)
                    assert validate(image, labels, conn, count), (name, h, w, conn)
                    counts.add(count)
                    cases += 1
                assert len(counts) == 1
    print("Correction : {} exécutions validées".format(cases))


def measure(function, image, conn, repetitions):
    start = time.perf_counter()
    function(image, conn)  # warm-up, non mesuré
    if time.perf_counter() - start > 2:  # cas très lents : 3 répétitions
        repetitions = min(repetitions, 3)
    times = []
    for _ in range(repetitions):
        gc.collect()
        start = time.perf_counter()
        function(image, conn)
        times.append(time.perf_counter() - start)
    gc.collect()
    tracemalloc.start()  # mémoire mesurée à part, pour ne pas fausser le temps
    try:
        _, count = function(image, conn)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    spread = statistics.stdev(times) if len(times) > 1 else 0.0
    return statistics.mean(times), spread, peak, count, len(times)


def study(name, xlabel, cases, functions, repetitions, bars=False):
    """cases : liste de (valeur en abscisse, image)."""
    rows = []
    print("Étude en cours :", name, flush=True)
    for conn in (4, 8):
        for x, image in cases:
            for algo, function in functions.items():
                mean, spread, peak, count, n_runs = measure(function, image, conn, repetitions)
                rows.append(dict(x=x, algorithm=algo, connectivity=conn,
                                 pixels=image.size, density=round(float(image.mean()), 4),
                                 components=count, time_mean_s=mean,
                                 time_std_s=spread, peak_bytes=peak,
                                 repetitions=n_runs))
    with (OUT / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    xs = [x for x, _ in cases]
    for key, ylabel, scale, suffix in (("time_mean_s", "Temps (ms)", 1000, "time"),
                                       ("peak_bytes", "Pic mémoire tracée (MiB)",
                                        1 / 2**20, "memory")):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, conn in zip(axes, (4, 8)):
            for i, algo in enumerate(functions):
                sel = [r for r in rows
                       if r["algorithm"] == algo and r["connectivity"] == conn]
                ys = [r[key] * scale for r in sel]
                err = ([r["time_std_s"] * scale for r in sel]
                       if key == "time_mean_s" else None)
                if bars:
                    width = 0.8 / len(functions)
                    ax.bar(np.arange(len(xs)) + i * width - 0.4 + width / 2, ys,
                           width, yerr=err, label=algo)
                    ax.set_xticks(np.arange(len(xs)), xs, rotation=45, ha="right")
                else:
                    ax.errorbar(xs, ys, yerr=err, marker="o", label=algo)
                    if name == "size":
                        ax.set_xscale("log")
                        ax.set_yscale("log")
            ax.set_title("{}-connexité".format(conn))
            ax.set_xlabel(xlabel)
            ax.grid(True, alpha=0.3)
        axes[0].set_ylabel(ylabel)
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(OUT / "{}_{}.png".format(name, suffix), dpi=200)
        plt.close(fig)
    print("Étude terminée :", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    quick = parser.parse_args().quick
    OUT.mkdir(parents=True, exist_ok=True)
    check_correctness()
    reps = 3 if quick else 10
    sides = (32, 64, 128) if quick else (32, 64, 128, 256)
    n = 64 if quick else 256

    study("size", "Nombre de pixels",
          [(s * s, make_image(s, s)) for s in sides], MAIN, reps)
    study("density", "Densité demandée",
          [(d / 10, make_image(n, n, density=d / 10)) for d in range(1, 10)],
          MAIN, reps)
    study("patterns", "Motif",
          [(p, make_image(n, n, p)) for p in PATTERNS], MAIN, reps, bars=True)
    study("components", "Nombre de composantes",
          [(c, make_image(n, n, "large_regions", count=c)) for c in (1, 4, 16, 64)],
          MAIN, reps)
    study("ablation", "Motif",
          [(p, make_image(n, n, p)) for p in ("random", "checkerboard", "full", "comb")],
          ABLATION, reps, bars=True)

    (OUT / "environment.txt").write_text(
        "OS: {}\nCPU: {}\nPython: {}\nNumPy: {}\nMatplotlib: {}\n"
        "Répétitions: {}\nGraine: {}\n".format(
            platform.platform(), platform.processor(), platform.python_version(),
            np.__version__, matplotlib.__version__, reps, SEED), encoding="utf-8")
    print("Résultats dans", OUT)


if __name__ == "__main__":
    main()