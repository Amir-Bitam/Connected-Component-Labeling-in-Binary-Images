"""Pair 3: Connected Component Labeling with Union-Find (two-pass algorithm)."""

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


# --------------------------------------------------------------------------
# Disjoint-set forest
# --------------------------------------------------------------------------
class UnionFind:
    """Disjoint-set forest over the provisional labels 1, 2, 3, ...

    Index 0 is reserved for the background and never belongs to a set.
    Two optional heuristics can be switched on to study their effect:

    * ``path_compression``: after a ``find``, every visited node points
      directly to the root.
    * ``union_by_size``: the root of the smaller tree is attached under the
      root of the larger one.

    With both flags off (default) this is the textbook structure used by the
    baseline.
    """

    def __init__(self, path_compression=False, union_by_size=False):
        self.parent = [0]  # parent[l] == l  <=>  l is a root
        self.size = [0]    # only meaningful for roots
        self.path_compression = path_compression
        self.union_by_size = union_by_size

    def make_set(self, label):
        """Create the singleton set {label}; labels are created as 1, 2, 3..."""
        if label != len(self.parent):
            raise ValueError("labels must be created consecutively from 1")
        self.parent.append(label)
        self.size.append(1)

    def find(self, label):
        """Return the representative (root) of the set containing ``label``."""
        parent = self.parent
        root = label
        while parent[root] != root:
            root = parent[root]
        if self.path_compression:
            while parent[label] != root:
                parent[label], label = root, parent[label]
        return root

    def union(self, a, b):
        """Merge the sets containing ``a`` and ``b``; return the new root."""
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return root_a
        if self.union_by_size and self.size[root_a] < self.size[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a
        if self.union_by_size:
            self.size[root_a] += self.size[root_b]
        return root_a


# --------------------------------------------------------------------------
# Baseline: textbook two-pass labeling
# --------------------------------------------------------------------------
def _previous_neighbors(connectivity):
    """Neighbors already visited by a row-major scan."""
    if connectivity == 4:
        return ((0, -1), (-1, 0))                      # W, N
    if connectivity == 8:
        return ((0, -1), (-1, -1), (-1, 0), (-1, 1))   # W, NW, N, NE
    raise ValueError("connectivity must be 4 or 8")


def _two_pass_ccl(image, connectivity, uf):
    offsets = _previous_neighbors(connectivity)
    height, width = image.shape
    labels = np.zeros((height, width), dtype=np.int32)
    next_label = 0

    # First pass: provisional labels + equivalences.
    for r in range(height):
        for c in range(width):
            if image[r, c] == 0:
                continue
            found = []
            for dr, dc in offsets:
                nr, nc = r + dr, c + dc
                if nr >= 0 and 0 <= nc < width and labels[nr, nc] != 0:
                    found.append(int(labels[nr, nc]))
            if not found:
                next_label += 1
                uf.make_set(next_label)
                labels[r, c] = next_label
            else:
                labels[r, c] = found[0]
                for other in found[1:]:
                    uf.union(found[0], other)

    # Second pass: replace each label by a consecutive id of its root.
    final_id = {}
    count = 0
    for r in range(height):
        for c in range(width):
            label = labels[r, c]
            if label == 0:
                continue
            root = uf.find(int(label))
            if root not in final_id:
                count += 1
                final_id[root] = count
            labels[r, c] = final_id[root]
    return labels, count


def union_find(image, connectivity=4):
    """Return ``(labels, count)`` using two-pass Union-Find labeling.

    Baseline: plain ``find`` (no compression), arbitrary ``union`` direction.
    Time O(H*W * cost(find)), space O(H*W) (labels + parent array).
    The input image is never modified.
    """
    return _two_pass_ccl(image, connectivity, UnionFind())


def union_find_variant(image, connectivity=4, path_compression=False,
                       union_by_size=False):
    """Baseline structure with selectable heuristics (ablation study)."""
    uf = UnionFind(path_compression=path_compression,
                   union_by_size=union_by_size)
    return _two_pass_ccl(image, connectivity, uf)


# --------------------------------------------------------------------------
# Optimized two-pass labeling
# --------------------------------------------------------------------------
def _find_halving(parent, x):
    """Find with path halving (one-pass path compression)."""
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _merge(parent, a, b):
    """Union by index: the smaller label always becomes the root."""
    a = _find_halving(parent, a)
    b = _find_halving(parent, b)
    if a < b:
        parent[b] = a
    elif b < a:
        parent[a] = b


def union_find_optimized(image, connectivity=4):
    """Return ``(labels, count)`` using an optimized two-pass Union-Find CCL.

    Optimizations (same interface and output as ``union_find``):
    1. Image padded with a 1-pixel zero border -> no bound checks; the image
       is addressed as a flat array (one integer index per pixel).
    2. Only foreground pixels are visited (``np.flatnonzero``).
    3. Decision-tree neighbor tests: in 8-connectivity, W/NW/N/NE are mostly
       already equivalent (e.g. if N is set, W, NW and NE are connected to it),
       so at most one union is needed per pixel instead of up to three.
    4. Path halving + "smaller label becomes root", which keeps
       ``parent[l] <= l``: the second pass then needs no ``find`` at all and
       becomes one linear sweep over the provisional labels plus one
       vectorized NumPy lookup-table (LUT) pass over the pixels.
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    height, width = image.shape
    wp = width + 2
    padded = np.zeros((height + 2, wp), dtype=np.uint8)
    padded[1:-1, 1:-1] = image

    lab = [0] * padded.size          # flat provisional labels
    parent = [0]                     # parent[l] <= l, parent[l] == l for roots
    n = 0
    foreground = np.flatnonzero(padded).tolist()

    if connectivity == 4:
        for i in foreground:
            north = lab[i - wp]
            west = lab[i - 1]
            if north:
                lab[i] = north
                if west and west != north:
                    _merge(parent, north, west)
            elif west:
                lab[i] = west
            else:
                n += 1
                parent.append(n)
                lab[i] = n
    else:
        for i in foreground:
            north = lab[i - wp]
            if north:
                # W, NW and NE are already equivalent to N: no union needed.
                lab[i] = north
                continue
            west = lab[i - 1]
            west = west or lab[i - wp - 1]      # W and NW are adjacent
            north_east = lab[i - wp + 1]
            if west:
                lab[i] = west
                if north_east and north_east != west:
                    _merge(parent, west, north_east)
            elif north_east:
                lab[i] = north_east
            else:
                n += 1
                parent.append(n)
                lab[i] = n

    # Resolve equivalences in one forward sweep (valid because parent[l] <= l).
    lut = [0] * (n + 1)
    count = 0
    for label in range(1, n + 1):
        p = parent[label]
        if p == label:
            count += 1
            lut[label] = count
        else:
            lut[label] = lut[p]

    flat = np.array(lab, dtype=np.int32)
    flat = np.array(lut, dtype=np.int32)[flat]
    labels = np.ascontiguousarray(flat.reshape(height + 2, wp)[1:-1, 1:-1])
    return labels, count


def _run_experiments(show_graphs=False):
    run_algorithm_experiments(
        {
            "Baseline": union_find,
            "Optimized": union_find_optimized,
        },
        "union_find",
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