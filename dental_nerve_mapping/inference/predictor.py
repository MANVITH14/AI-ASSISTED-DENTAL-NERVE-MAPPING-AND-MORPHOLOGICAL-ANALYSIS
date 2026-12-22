"""
predictor.py

Production inference module.

Responsibilities:
- Load YOLO model
- Perform inference
- Return Ultralytics Result object

No saving.
No printing.
No hardcoded output paths.
"""

from pathlib import Path
from ultralytics import YOLO


class Predictor:
    """
    Reusable predictor class.
    """

    def __init__(self, model_path: str):

        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(self.model_path)

        self.model = YOLO(str(self.model_path))
        self._apply_environment_patch()

    def _apply_environment_patch(self) -> None:
        """Non-invasive runtime patch for Ultralytics compatibility when Segment head lacks detect."""
        try:
            import ultralytics.nn.modules.head as H
            if hasattr(self.model, "model") and hasattr(self.model.model, "model") and len(self.model.model.model) > 0:
                last_module = self.model.model.model[-1]
                if isinstance(last_module, H.Segment) and not hasattr(last_module, "detect"):
                    last_module.detect = H.Detect.forward
        except Exception:
            pass

    def predict(
        self,
        image_path: str,
        conf: float = 0.25,
        retina_masks: bool = True,
    ):

        image = Path(image_path)

        if not image.exists():
            raise FileNotFoundError(image)

        results = self.model.predict(
            source=str(image),
            conf=conf,
            retina_masks=retina_masks,
            save=False,
            verbose=False,
        )

        return results[0]