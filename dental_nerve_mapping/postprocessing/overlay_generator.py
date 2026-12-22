"""
overlay_generator.py

Generates a single clinical visualization combining the original panoramic
X-ray with the mandibular canal mask, tooth mask, centerline, and an optional
distance measurement.

The output is a single RGB image suitable for:
- Flask dashboard
- PDF report
- Project presentation

Overlay rules:
- Original image keeps a grayscale appearance.
- Canal mask   -> blue, 45% transparency.
- Tooth mask   -> red,  45% transparency.
- Centerline   -> yellow (solid).
- Distance line -> green (solid).
- Distance text -> drawn top-left when distance is available.

Only OpenCV and NumPy are used. No matplotlib, no GUI, no file writing inside
the class. The optional ``__main__`` block demonstrates usage and writes an
example overlay to ``output/pipeline/clinical_overlay.png``.

Author: Dental Nerve Mapping Pipeline
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import cv2
import numpy as np


class OverlayGenerator:
    """
    Builds a color-coded clinical overlay from pipeline outputs.

    The generator layers colourised binary masks on top of the original
    radiograph, draws the nerve centerline, and (optionally) renders the
    measured distance between the canal and the tooth structure.
    """

    #: BGR colour for the mandibular canal mask.
    CANAL_COLOR: tuple = (255, 128, 0)
    #: BGR colour for the tooth mask.
    TOOTH_COLOR: tuple = (0, 0, 255)
    #: BGR colour for the centerline.
    CENTERLINE_COLOR: tuple = (0, 255, 255)
    #: BGR colour for the distance line.
    DISTANCE_COLOR: tuple = (0, 255, 0)
    #: BGR colour for the distance text.
    TEXT_COLOR: tuple = (0, 255, 0)

    #: Mixing weight (0..1) for the masks (45% => 0.45).
    MASK_ALPHA: float = 0.45
    #: Line thickness for the centerline.
    CENTERLINE_THICKNESS: int = 2
    #: Line thickness for the distance line.
    DISTANCE_THICKNESS: int = 2
    #: Font scale for the distance text.
    TEXT_SCALE: float = 0.7
    #: Text thickness for the distance text.
    TEXT_THICKNESS: int = 2

    def generate(
        self,
        original_image: np.ndarray,
        canal_mask: np.ndarray,
        tooth_mask: np.ndarray,
        centerline: np.ndarray,
        distance: Optional[Any] = None,
    ) -> np.ndarray:
        """
        Produce the final clinical overlay image.

        Parameters
        ----------
        original_image : np.ndarray
            Grayscale (H, W) or BGR/RGB (H, W, 3) panoramic X-ray.
        canal_mask : np.ndarray
            Binary mask of the mandibular canal (non-zero = canal).
        tooth_mask : np.ndarray
            Binary mask of the tooth structure (non-zero = tooth).
        centerline : np.ndarray
            Binary mask of the canal centerline (non-zero = centerline).
        distance : Optional[Any]
            Optional distance measurement. May be:
            - a number (pixel distance), or
            - a dict with a ``distance_pixels`` key (produced by
              ``measure_distance`` in ``distance_engine.py``).
            If ``None``, no distance line or text is drawn.

        Returns
        -------
        np.ndarray
            RGB (H, W, 3) overlay image, ``np.uint8``.

        Raises
        ------
        ValueError
            If ``original_image`` is empty or if the mask dimensions do not
            match the original image dimensions.
        """
        overlay = self._to_rgb(original_image)

        height, width = overlay.shape[:2]

        # ------------------------------------------------------------------
        # Validate inputs
        # ------------------------------------------------------------------
        for name, mask in (
            ("canal_mask", canal_mask),
            ("tooth_mask", tooth_mask),
            ("centerline", centerline),
        ):
            self._validate_mask(mask, height, width, name)

        # ------------------------------------------------------------------
        # 1. Canal mask (blue, 45% transparency)
        # ------------------------------------------------------------------
        overlay = self._blend_mask(overlay, canal_mask, self.CANAL_COLOR)

        # ------------------------------------------------------------------
        # 2. Tooth mask (red, 45% transparency)
        # ------------------------------------------------------------------
        overlay = self._blend_mask(overlay, tooth_mask, self.TOOTH_COLOR)

        # ------------------------------------------------------------------
        # 3. Centerline (yellow, solid)
        # ------------------------------------------------------------------
        ys, xs = np.where(centerline > 0)
        if len(xs) > 0:
            for x, y in zip(xs.tolist(), ys.tolist()):
                cv2.circle(
                    overlay,
                    (int(x), int(y)),
                    radius=self.CENTERLINE_THICKNESS // 2,
                    color=self.CENTERLINE_COLOR,
                    thickness=-1,
                )

        # ------------------------------------------------------------------
        # 4. Distance line and text (optional)
        # ------------------------------------------------------------------
        distance_pixels = self._extract_distance_pixels(distance)

        if distance_pixels is not None:

            # Pass the full distance payload so the generator can draw the
            # line between the actual nearest tooth and canal-mask points.
            points = self._extract_closest_points(distance)

            overlay = self._draw_distance(
                overlay,
                distance_pixels,
                closest_tooth=points.get("closest_tooth"),
                closest_canal=points.get("closest_canal"),
            )

        return overlay

    # --------------------------------------------------------------------
    # Internal helpers
    # --------------------------------------------------------------------
    def _to_rgb(self, image: np.ndarray) -> np.ndarray:
        """
        Normalise an input image to a 3-channel ``np.uint8`` BGR array.

        Grayscale input is replicated across three channels. Colour input is
        used as-is (assumed BGR, matching OpenCV conventions).
        """
        if image is None or image.size == 0:
            raise ValueError("original_image must not be empty.")

        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        if image.ndim == 3 and image.shape[2] == 3:
            return image.astype(np.uint8).copy()

        raise ValueError(
            "original_image must be grayscale (H, W) or BGR (H, W, 3)."
        )

    def _validate_mask(
        self,
        mask: np.ndarray,
        height: int,
        width: int,
        name: str,
    ) -> None:
        """
        Ensure a mask is 2-D and matches the overlay dimensions.
        """
        if mask is None or mask.ndim != 2:
            raise ValueError(f"{name} must be a 2-D array.")

        if mask.shape[0] != height or mask.shape[1] != width:
            raise ValueError(
                f"{name} shape {mask.shape} does not match "
                f"original image shape ({height}, {width})."
            )

    def _blend_mask(
        self,
        base: np.ndarray,
        mask: np.ndarray,
        color: tuple,
    ) -> np.ndarray:
        """
        Blend a colourised binary mask over the base image with fixed alpha.

        Only pixels where the mask is non-zero are tinted. The mask is
        projected onto a solid colour layer which is then blended onto the
        base using ``MASK_ALPHA``.
        """
        coloured = np.zeros_like(base, dtype=np.uint8)
        coloured[mask > 0] = color

        overlay = base.copy()
        region = mask > 0

        if np.any(region):
            overlay[region] = cv2.addWeighted(
                base[region].astype(np.float32),
                1.0 - self.MASK_ALPHA,
                coloured[region].astype(np.float32),
                self.MASK_ALPHA,
                0.0,
            ).astype(np.uint8)

        return overlay

    def _extract_distance_pixels(
        self,
        distance: Optional[Any],
    ) -> Optional[float]:
        """
        Extract a scalar pixel distance from the ``distance`` argument.

        Supports either a raw number or a dict returned by
        ``measure_distance`` (which contains ``distance_pixels``).
        """
        if distance is None:
            return None

        if isinstance(distance, dict):
            value = distance.get("distance_pixels")
            if value is None:
                return None
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        try:
            return float(distance)
        except (TypeError, ValueError):
            return None

    def _extract_closest_points(
        self,
        distance: Optional[Any],
    ) -> Dict[str, Any]:
        """
        Extract the nearest tooth and canal coordinates from ``distance``.

        The distance dict produced by ``measure_distance`` stores these as
        ``closest_tooth`` and ``closest_canal`` in ``(row, col)`` order.

        Parameters
        ----------
        distance : Optional[Any]
            The distance payload (dict or scalar).

        Returns
        -------
        Dict[str, Any]
            A dict with ``closest_tooth`` and ``closest_canal`` (or ``None``).
        """
        result: Dict[str, Any] = {
            "closest_tooth": None,
            "closest_canal": None,
        }

        if isinstance(distance, dict):
            result["closest_tooth"] = distance.get("closest_tooth")
            result["closest_canal"] = distance.get("closest_canal")

        return result

    def _draw_distance(
        self,
        overlay: np.ndarray,
        distance_pixels: float,
        closest_tooth: Optional[tuple] = None,
        closest_canal: Optional[tuple] = None,
    ) -> np.ndarray:
        """
        Draw the green distance line and top-left text annotation.

        The line connects the nearest tooth point to the nearest canal-mask
        point using the coordinates reported by ``measure_distance``. If
        valid coordinates are unavailable, the line is omitted; only the text
        is drawn. No artificial fallback line is ever rendered.
        """
        # Draw the actual closest-point segment between tooth and canal.
        if closest_tooth is not None and closest_canal is not None:
            cv2.line(
                overlay,
                (int(closest_tooth[1]), int(closest_tooth[0])),
                (int(closest_canal[1]), int(closest_canal[0])),
                self.DISTANCE_COLOR,
                self.DISTANCE_THICKNESS,
            )

        # Distance text in the top-left corner.
        text = f"Distance: {distance_pixels:.2f} px"
        org = (12, 34)
        cv2.putText(
            overlay,
            text,
            org,
            cv2.FONT_HERSHEY_SIMPLEX,
            self.TEXT_SCALE,
            self.TEXT_COLOR,
            self.TEXT_THICKNESS,
            cv2.LINE_AA,
        )

        return overlay


def _load_grayscale(path: str) -> np.ndarray:
    """Load an image as grayscale (safely raising if unreadable)."""
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Cannot load image: {path}")
    return image


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # Demonstration
    # ------------------------------------------------------------------
    import os

    base = "output/pipeline"

    original = _load_grayscale(os.path.join(base, "canal_mask.png"))
    canal = _load_grayscale(os.path.join(base, "canal_mask.png"))
    tooth = _load_grayscale(os.path.join(base, "tooth_mask.png"))
    center = _load_grayscale(os.path.join(base, "centerline.png"))

    # Sample distance payload (as produced by distance_engine.measure_distance).
    sample_distance: Dict[str, float] = {"distance_pixels": 12.34}

    generator = OverlayGenerator()
    overlay = generator.generate(
        original_image=original,
        canal_mask=canal,
        tooth_mask=tooth,
        centerline=center,
        distance=sample_distance,
    )

    out_path = os.path.join(base, "clinical_overlay.png")
    os.makedirs(base, exist_ok=True)
    cv2.imwrite(out_path, overlay)

    print("Overlay generated successfully.")
