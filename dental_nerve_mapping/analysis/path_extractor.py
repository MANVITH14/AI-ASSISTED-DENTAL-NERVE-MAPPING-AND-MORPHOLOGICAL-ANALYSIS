"""
path_extractor.py

Converts a binary centerline skeleton image into an ordered sequence of
coordinates representing the traced nerve path.

The binary skeleton is produced upstream by
``dental_nerve_mapping.postprocessing.centerline_service`` (a uint8 image
containing ``0`` and ``255`` values). This module consumes that image and
returns a single ordered ``(N, 2)`` NumPy array of shape ``[[row, col], ...]``
suitable for the morphological analysis engine
(``dental_nerve_mapping.analysis.morphological``).

The extraction algorithm is deliberately implemented with **NumPy only**. OpenCV
is used exclusively inside the stand-alone ``__main__`` demonstration to load a
PNG file from disk; it is never imported by the core path-extraction logic.

Algorithm overview
------------------
1. Binarize the input image (``image > 0``).
2. Locate all skeleton pixels (``np.argwhere``) in ``[row, col]`` order.
3. Detect endpoints using 8-neighbour connectivity (a skeleton pixel with
   exactly one foreground neighbour is an endpoint).
4. Select a traversal start point:
   - exactly two endpoints -> start from one of them;
   - one endpoint (degenerate) -> start from it;
   - no endpoints (closed loop) -> start from the first skeleton pixel;
5. Traverse the skeleton greedily:
   - at each step, consider the unvisited 8-connected foreground neighbours;
   - choose the neighbour whose direction deviates least from the previous
     movement vector, preserving the smooth anatomical course of the canal;
   - never revisit a pixel;
   - stop when no valid unvisited neighbour remains.
6. If the skeleton is broken into multiple components, the longest connected
   path is returned (the dominant nerve branch).
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

# 8-neighbourhood offsets in [row, col] order.
_NEIGHBOUR_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1), (0, 1),
    (1, -1), (1, 0), (1, 1),
)


class PathExtractor:
    """
    Extracts an ordered nerve path from a binary centerline image.

    The class owns a single responsibility: converting a binary skeleton into
    an ordered coordinate sequence. It is stateless after construction, so a
    single instance may be reused across many images.

    Parameters
    ----------
    connectivity : int, optional
        Number of neighbours used for connectivity. Defaults to ``8``
        (8-connectivity). Only ``8`` is currently supported.
    """

    def __init__(self, connectivity: int = 8) -> None:
        if connectivity != 8:
            raise ValueError(
                "Only 8-connectivity is supported, got connectivity="
                f"{connectivity}."
            )
        self._connectivity: int = connectivity

    def extract(self, binary_image: np.ndarray) -> np.ndarray:
        """
        Extract an ordered path from a binary centerline image.

        Parameters
        ----------
        binary_image : numpy.ndarray
            Binary (or positive-valued) centerline skeleton image. Any nonzero
            value is treated as a skeleton pixel. Shape ``(H, W)``.

        Returns
        -------
        numpy.ndarray
            Ordered path of shape ``(N, 2)`` with integer coordinates in
            ``[row, col]`` format. Returns an empty array of shape ``(0, 2)``
            when the image contains no skeleton pixels.

        Raises
        ------
        ValueError
            If ``binary_image`` is not a 2-D array.
        """
        if binary_image.ndim != 2:
            raise ValueError(
                f"Expected a 2-D binary image, got shape {binary_image.shape}."
            )

        binary = binary_image[:, :] > 0

        skeleton_pixels = self._find_skeleton_pixels(binary)
        if skeleton_pixels.size == 0:
            return np.empty(shape=(0, 2), dtype=np.intp)

        # Single pixel: the whole path is that pixel.
        if skeleton_pixels.shape[0] == 1:
            return skeleton_pixels.astype(np.intp, copy=True)

        components = self._find_connected_components(binary)
        if not components:
            return np.empty(shape=(0, 2), dtype=np.intp)

        # For a broken skeleton, keep the longest connected component.
        longest = max(components, key=lambda comp: len(comp))
        return self._trace_component(longest)

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------
    def extract_many(self, binary_images: Sequence[np.ndarray]) -> List[np.ndarray]:
        """
        Extract ordered paths from a sequence of binary images.

        Parameters
        ----------
        binary_images : sequence of numpy.ndarray
            Each element is a binary centerline image.

        Returns
        -------
        list of numpy.ndarray
            One ordered path per input image, in the same order.
        """
        return [self.extract(image) for image in binary_images]

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _find_skeleton_pixels(self, binary: np.ndarray) -> np.ndarray:
        """
        Return the coordinates of all foreground (skeleton) pixels.

        Parameters
        ----------
        binary : numpy.ndarray
            Boolean array marking skeleton pixels.

        Returns
        -------
        numpy.ndarray
            Integer array of shape ``(N, 2)`` in ``[row, col]`` order.
        """
        return np.argwhere(binary)

    def _find_connected_components(
        self, binary: np.ndarray
    ) -> List[np.ndarray]:
        """
        Partition the skeleton pixels into connected components.

        Parameters
        ----------
        binary : numpy.ndarray
            Boolean array marking skeleton pixels.

        Returns
        -------
        list of numpy.ndarray
            Each item is an ``(M, 2)`` array of pixel coordinates belonging to
            one connected component.
        """
        pixels = self._find_skeleton_pixels(binary)
        if pixels.size == 0:
            return []

        pixel_set = set(map(tuple, pixels.tolist()))
        visited: set = set()
        components: List[np.ndarray] = []

        for pixel in pixels:
            key = (int(pixel[0]), int(pixel[1]))
            if key in visited:
                continue
            component = self._flood_fill(key, pixel_set, visited)
            components.append(component)

        return components

    def _flood_fill(
        self,
        start: Tuple[int, int],
        pixel_set: set,
        visited: set,
    ) -> np.ndarray:
        """
        Collect all pixels in a single connected component via BFS.

        Parameters
        ----------
        start : tuple of int
            Starting ``(row, col)`` pixel.
        pixel_set : set
            Set of all skeleton pixels as ``(row, col)`` tuples.
        visited : set
            Set of already visited pixel keys; mutated in place.

        Returns
        -------
        numpy.ndarray
            ``(M, 2)`` array of pixel coordinates in the component.
        """
        stack: List[Tuple[int, int]] = [start]
        visited.add(start)
        component: List[Tuple[int, int]] = [start]

        while stack:
            current = stack.pop()
            for dr, dc in _NEIGHBOUR_OFFSETS:
                neighbour = (current[0] + dr, current[1] + dc)
                if neighbour in pixel_set and neighbour not in visited:
                    visited.add(neighbour)
                    component.append(neighbour)
                    stack.append(neighbour)

        return np.asarray(component, dtype=np.intp)

    def _find_endpoints(self, component: np.ndarray) -> np.ndarray:
        """
        Detect endpoints of a component using 8-neighbour connectivity.

        A skeleton pixel is an endpoint when it has exactly one foreground
        neighbour within its 3x3 neighbourhood.

        Parameters
        ----------
        component : numpy.ndarray
            ``(M, 2)`` array of pixel coordinates in ``[row, col]`` order.

        Returns
        -------
        numpy.ndarray
            ``(E, 2)`` array of endpoint coordinates. ``E`` may be 0, 1 or 2.
        """
        if component.shape[0] == 0:
            return np.empty(shape=(0, 2), dtype=np.intp)

        pixel_set = set(map(tuple, component.tolist()))
        endpoints: List[Tuple[int, int]] = []

        for pixel in component:
            row, col = int(pixel[0]), int(pixel[1])
            neighbour_count = 0
            for dr, dc in _NEIGHBOUR_OFFSETS:
                if (row + dr, col + dc) in pixel_set:
                    neighbour_count += 1
            if neighbour_count == 1:
                endpoints.append((row, col))

        return np.asarray(endpoints, dtype=np.intp)

    def _trace_component(self, component: np.ndarray) -> np.ndarray:
        """
        Trace an ordered path through a single connected component.

        The traversal is greedy and direction-preserving: at each step the
        unvisited 8-connected neighbour whose direction deviates least from the
        previous movement vector is chosen. This keeps the traced path smooth
        and aligned with the anatomical course of the mandibular canal.

        Parameters
        ----------
        component : numpy.ndarray
            ``(M, 2)`` array of pixel coordinates in ``[row, col]`` order for a
            single connected component.

        Returns
        -------
        numpy.ndarray
            Ordered ``(K, 2)`` path of ``[row, col]`` coordinates.
        """
        if component.shape[0] == 0:
            return np.empty(shape=(0, 2), dtype=np.intp)

        endpoints = self._find_endpoints(component)
        if endpoints.shape[0] >= 1:
            start = (int(endpoints[0, 0]), int(endpoints[0, 1]))
        else:
            # No endpoints: closed loop. Start anywhere.
            start = (int(component[0, 0]), int(component[0, 1]))

        pixel_set = set(map(tuple, component.tolist()))
        visited: set = {start}

        path: List[Tuple[int, int]] = [start]
        current = start
        previous_vector: Optional[Tuple[int, int]] = None

        while True:
            candidates = self._unvisited_neighbours(current, pixel_set, visited)
            if not candidates:
                break

            next_pixel = self._select_next(candidates, current, previous_vector)
            path.append(next_pixel)
            visited.add(next_pixel)
            previous_vector = (
                next_pixel[0] - current[0],
                next_pixel[1] - current[1],
            )
            current = next_pixel

        return np.asarray(path, dtype=np.intp)

    def _unvisited_neighbours(
        self,
        pixel: Tuple[int, int],
        pixel_set: set,
        visited: set,
    ) -> List[Tuple[int, int]]:
        """
        Return the unvisited 8-connected foreground neighbours of ``pixel``.

        Parameters
        ----------
        pixel : tuple of int
            Current ``(row, col)`` pixel.
        pixel_set : set
            All skeleton pixels in the component.
        visited : set
            Pixels already included in the path.

        Returns
        -------
        list of tuple
            Unvisited neighbour coordinates.
        """
        neighbours: List[Tuple[int, int]] = []
        for dr, dc in _NEIGHBOUR_OFFSETS:
            neighbour = (pixel[0] + dr, pixel[1] + dc)
            if neighbour in pixel_set and neighbour not in visited:
                neighbours.append(neighbour)
        return neighbours

    def _select_next(
        self,
        candidates: List[Tuple[int, int]],
        current: Tuple[int, int],
        previous_vector: Optional[Tuple[int, int]],
    ) -> Tuple[int, int]:
        """
        Choose the next path pixel that best preserves direction.

        Among the candidate neighbours, the one whose movement vector deviates
        least from the previous movement vector is selected. When there is no
        previous vector (first step), the candidate with the smallest change
        from the initial direction (the first candidate) is chosen.

        Parameters
        ----------
        candidates : list of tuple
            Unvisited neighbour coordinates.
        current : tuple of int
            Current ``(row, col)`` pixel.
        previous_vector : tuple of int or None
            The previous movement vector ``(dr, dc)``, or ``None`` on the first
            step.

        Returns
        -------
        tuple of int
            The selected ``(row, col)`` neighbour.
        """
        if previous_vector is None:
            # No previous direction: pick the candidate with the smallest
            # deviation from the initial offset ordering (i.e. the first one).
            return candidates[0]

        prev_norm = float(np.hypot(previous_vector[0], previous_vector[1]))
        if prev_norm < 1e-12:
            return candidates[0]

        best: Optional[Tuple[int, int]] = None
        best_score: float = float("inf")

        for candidate in candidates:
            movement = (candidate[0] - current[0], candidate[1] - current[1])
            move_norm = float(np.hypot(movement[0], movement[1]))
            if move_norm < 1e-12:
                continue
            # Cosine of the angle between the previous and new movement vectors.
            dot = (
                previous_vector[0] * movement[0]
                + previous_vector[1] * movement[1]
            )
            cosine = dot / (prev_norm * move_norm)
            # Cost: 1 - cosine is 0 for straight continuation, grows with turn.
            score = 1.0 - float(np.clip(cosine, -1.0, 1.0))
            if score < best_score:
                best_score = score
                best = candidate

        return best if best is not None else candidates[0]


def extract_ordered_path(binary_image: np.ndarray) -> np.ndarray:
    """
    Extract an ordered nerve path from a binary centerline image.

    Convenience wrapper around :class:`PathExtractor`.

    Parameters
    ----------
    binary_image : numpy.ndarray
        Binary centerline skeleton image of shape ``(H, W)``.

    Returns
    -------
    numpy.ndarray
        Ordered path of shape ``(N, 2)`` in ``[row, col]`` format.
    """
    return PathExtractor().extract(binary_image)


if __name__ == "__main__":
    import sys

    import cv2

    ROOT = r"c:/Nerve mapping"
    if len(sys.argv) > 1:
        png_path = sys.argv[1]
    else:
        png_path = f"{ROOT}/output/pipeline/centerline.png"

    print(f"Loading binary image: {png_path}")
    gray = cv2.imread(png_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not load image: {png_path}")

    path = PathExtractor().extract(gray)

    print(f"Number of path points: {path.shape[0]}")
    if path.shape[0] > 0:
        print(f"First point: [{int(path[0, 0])}, {int(path[0, 1])}]")
        print(f"Last point: [{int(path[-1, 0])}, {int(path[-1, 1])}]")
    else:
        print("First point: N/A")
        print("Last point: N/A")
