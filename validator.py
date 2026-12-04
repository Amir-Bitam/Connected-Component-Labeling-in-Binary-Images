"""Independent breadth-first verification and small reference tests for CCL."""

from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np


def _neighbor_offsets(connectivity: int) -> Tuple[Tuple[int, int], ...]:
    if connectivity == 4:
        return ((-1, 0), (1, 0), (0, -1), (0, 1))
    if connectivity == 8:
        return (
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        )
    raise ValueError("connectivity must be 4 or 8")


def validate(
    image: np.ndarray,
    labels: np.ndarray,
    connectivity: int = 4,
    count: Optional[int] = None,
) -> bool:
    """Return whether ``labels`` are a valid CCL result for ``image``.

    A breadth-first traversal independently discovers the image components.
    Invalid results return ``False``; an unsupported connectivity raises
    ``ValueError``.
    """
    offsets = _neighbor_offsets(connectivity)
    image_array = np.asarray(image)
    label_array = np.asarray(labels)
    if image_array.ndim != 2 or label_array.ndim != 2:
        return False
    if image_array.shape != label_array.shape or image_array.size == 0:
        return False
    if image_array.dtype != np.dtype(np.uint8):
        return False
    if not np.isin(image_array, (0, 1)).all():
        return False
    if label_array.dtype != np.dtype(np.int32):
        return False
    if count is not None and (
        isinstance(count, (bool, np.bool_))
        or not isinstance(count, (int, np.integer))
    ):
        return False
    if np.any(label_array < 0):
        return False
    if np.any(label_array[image_array == 0] != 0):
        return False
    if np.any(label_array[image_array == 1] <= 0):
        return False

    height, width = image_array.shape
    visited = np.zeros((height, width), dtype=bool)
    component_labels = set()
    detected_count = 0

    for row in range(height):
        for column in range(width):
            if image_array[row, column] == 0 or visited[row, column]:
                continue
            detected_count += 1
            component_label = int(label_array[row, column])
            if component_label in component_labels:
                return False
            component_labels.add(component_label)
            queue = deque([(row, column)])
            visited[row, column] = True

            while queue:
                current_row, current_column = queue.popleft()
                if int(label_array[current_row, current_column]) != component_label:
                    return False
                for row_offset, column_offset in offsets:
                    neighbor_row = current_row + row_offset
                    neighbor_column = current_column + column_offset
                    if (
                        0 <= neighbor_row < height
                        and 0 <= neighbor_column < width
                        and image_array[neighbor_row, neighbor_column] == 1
                        and not visited[neighbor_row, neighbor_column]
                    ):
                        visited[neighbor_row, neighbor_column] = True
                        queue.append((neighbor_row, neighbor_column))

    if component_labels != set(range(1, detected_count + 1)):
        return False
    if count is not None and count != detected_count:
        return False
    return True


def run_reference_tests() -> List[str]:
    """Run fixed positive and negative examples for both connectivity rules."""
    cases: List[Tuple[str, np.ndarray, Dict[int, np.ndarray]]] = [
        ("empty image", np.zeros((2, 3), dtype=np.uint8), {
            4: np.zeros((2, 3), dtype=np.int32),
            8: np.zeros((2, 3), dtype=np.int32),
        }),
        ("full image", np.ones((2, 3), dtype=np.uint8), {
            4: np.ones((2, 3), dtype=np.int32),
            8: np.ones((2, 3), dtype=np.int32),
        }),
        ("single pixel", np.array([[1]], dtype=np.uint8), {
            4: np.array([[1]], dtype=np.int32),
            8: np.array([[1]], dtype=np.int32),
        }),
        ("diagonal pixels", np.array([[1, 0], [0, 1]], dtype=np.uint8), {
            4: np.array([[1, 0], [0, 2]], dtype=np.int32),
            8: np.array([[1, 0], [0, 1]], dtype=np.int32),
        }),
        ("checkerboard", np.array([
            [1, 0, 1],
            [0, 1, 0],
            [1, 0, 1],
        ], dtype=np.uint8), {
            4: np.array([[1, 0, 2], [0, 3, 0], [4, 0, 5]], dtype=np.int32),
            8: np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]], dtype=np.int32),
        }),
        ("multiple disconnected components", np.array([
            [1, 1, 0, 1],
            [1, 0, 0, 1],
            [0, 0, 1, 0],
        ], dtype=np.uint8), {
            4: np.array([[1, 1, 0, 2], [1, 0, 0, 2], [0, 0, 3, 0]], dtype=np.int32),
            8: np.array([[1, 1, 0, 2], [1, 0, 0, 2], [0, 0, 2, 0]], dtype=np.int32),
        }),
        ("single row", np.array([[1, 0, 1, 1, 0, 1]], dtype=np.uint8), {
            4: np.array([[1, 0, 2, 2, 0, 3]], dtype=np.int32),
            8: np.array([[1, 0, 2, 2, 0, 3]], dtype=np.int32),
        }),
        ("single column", np.array([[1], [1], [0], [1], [0], [1]], dtype=np.uint8), {
            4: np.array([[1], [1], [0], [2], [0], [3]], dtype=np.int32),
            8: np.array([[1], [1], [0], [2], [0], [3]], dtype=np.int32),
        }),
        ("project PDF example", np.array([
            [1, 1, 0, 0, 1, 0],
            [1, 0, 0, 1, 1, 0],
            [0, 0, 0, 0, 0, 0],
            [1, 1, 0, 1, 0, 0],
            [0, 1, 0, 1, 1, 0],
        ], dtype=np.uint8), {
            4: np.array([
                [1, 1, 0, 0, 2, 0],
                [1, 0, 0, 2, 2, 0],
                [0, 0, 0, 0, 0, 0],
                [3, 3, 0, 4, 0, 0],
                [0, 3, 0, 4, 4, 0],
            ], dtype=np.int32),
            8: np.array([
                [1, 1, 0, 0, 2, 0],
                [1, 0, 0, 2, 2, 0],
                [0, 0, 0, 0, 0, 0],
                [3, 3, 0, 4, 0, 0],
                [0, 3, 0, 4, 4, 0],
            ], dtype=np.int32),
        }),
    ]

    passed = []
    for name, image, expected_by_connectivity in cases:
        for connectivity in (4, 8):
            expected = expected_by_connectivity[connectivity]
            component_count = len(np.unique(expected[expected > 0]))
            if not validate(image, expected, connectivity, component_count):
                raise AssertionError(
                    "{} reference failed for {}-connectivity".format(
                        name, connectivity
                    )
                )
            passed.append("{} ({}-connectivity)".format(name, connectivity))

    negative_cases = [
        ("foreground assigned background", np.array([[0, 1]], dtype=np.uint8),
         np.array([[0, 0]], dtype=np.int32)),
        ("background assigned foreground", np.array([[1, 0]], dtype=np.uint8),
         np.array([[1, 1]], dtype=np.int32)),
        ("connected component split", np.array([[1, 1]], dtype=np.uint8),
         np.array([[1, 2]], dtype=np.int32)),
        ("disconnected components merged", np.array([[1, 0, 1]], dtype=np.uint8),
         np.array([[1, 0, 1]], dtype=np.int32)),
        ("non-consecutive labels", np.array([[1, 0, 1]], dtype=np.uint8),
         np.array([[1, 0, 3]], dtype=np.int32)),
        ("wrong component count", np.array([[1]], dtype=np.uint8),
         np.array([[1]], dtype=np.int32)),
        ("wrong label dtype", np.array([[1]], dtype=np.uint8),
         np.array([[1]], dtype=np.int64)),
        ("dimension mismatch", np.array([[1]], dtype=np.uint8),
         np.zeros((1, 2), dtype=np.int32)),
    ]
    for name, image, labels in negative_cases:
        count = 0 if name == "wrong component count" else None
        if validate(image, labels, 4, count):
            raise AssertionError("Incorrect labels were accepted: {}".format(name))
        passed.append("{} (rejected)".format(name))
    return passed


if __name__ == "__main__":
    for test_name in run_reference_tests():
        print("PASS:", test_name)
