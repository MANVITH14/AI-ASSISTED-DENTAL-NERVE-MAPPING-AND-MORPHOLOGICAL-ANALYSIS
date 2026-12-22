from dataclasses import dataclass, field
from typing import Any


@dataclass
class PipelineResult:

    success: bool

    message: str

    prediction: Any = None

    detection_summary: dict = field(default_factory=dict)

    morphology: Any = None

    canal_mask: Any = None
    tooth_mask: Any = None
    centerline: Any = None
    distance: Any = None

    canal_mask_path: str = ""
    tooth_mask_path: str = ""
    centerline_path: str = ""
    distance_path: str = ""
    clinical_overlay_path: str = ""

    measurement_available: bool = False
    measurement_reason: str = ""
