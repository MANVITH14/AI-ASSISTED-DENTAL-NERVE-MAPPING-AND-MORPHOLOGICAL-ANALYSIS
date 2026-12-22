"""
Production Dental AI Pipeline
"""

from pathlib import Path
import cv2

from dental_nerve_mapping.core.results import PipelineResult
from dental_nerve_mapping.inference.predictor import Predictor
from dental_nerve_mapping.postprocessing.extractor import extract_mask
from dental_nerve_mapping.postprocessing.mask_builder import build_combined_mask
from dental_nerve_mapping.postprocessing.centerline_service import generate_centerline
from dental_nerve_mapping.measurement.distance_engine import measure_distance
from dental_nerve_mapping.analysis.detection_summary import build_detection_summary
from dental_nerve_mapping.analysis.path_extractor import PathExtractor
from dental_nerve_mapping.analysis.morphological import MorphologicalAnalyzer
from dental_nerve_mapping.postprocessing.overlay_generator import OverlayGenerator


class DentalAnalyzer:

    def __init__(self, model_path: str):
        self.predictor = Predictor(model_path)

    def analyze(self, image_path: str, output_dir: str = "output/pipeline") -> PipelineResult:

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print("=" * 60)
        print("STEP 1 : Prediction")
        print("=" * 60)

        prediction = self.predictor.predict(image_path)
        detection_summary = build_detection_summary(prediction)

        print("Prediction Completed")

        print("=" * 60)
        print("STEP 2 : Canal Mask")
        print("=" * 60)

        canal_mask_path = output_dir / "canal_mask.png"

        canal_mask = extract_mask(
            prediction,
            image_path,
            class_id=5,
            output_path=str(canal_mask_path),
        )

        if cv2.countNonZero(canal_mask) == 0:
            return PipelineResult(
                success=False,
                message="Mandibular canal not detected.",
                prediction=prediction,
                detection_summary=detection_summary,
                canal_mask_path=str(canal_mask_path),
            )

        print("Canal Mask Created")

        print("=" * 60)
        print("STEP 3 : Tooth Mask")
        print("=" * 60)

        tooth_mask_path = output_dir / "tooth_mask.png"

        tooth_mask = build_combined_mask(
            prediction,
            image_path,
            class_ids=[11, 15, 30, 10, 8],
            output_path=str(tooth_mask_path),
        )

        print("Tooth Mask Created")

        print("=" * 60)
        print("STEP 4 : Centerline")
        print("=" * 60)

        centerline_path = output_dir / "centerline.png"

        centerline = generate_centerline(
            canal_mask,
            output_path=str(centerline_path),
        )

        if cv2.countNonZero(centerline) == 0:
            return PipelineResult(
                success=False,
                message="Unable to generate centerline.",
                prediction=prediction,
                detection_summary=detection_summary,
                canal_mask=canal_mask,
                tooth_mask=tooth_mask,
                canal_mask_path=str(canal_mask_path),
                tooth_mask_path=str(tooth_mask_path),
                centerline_path=str(centerline_path),
            )

        print("Centerline Created")

        ordered_path = PathExtractor().extract(centerline)

        if ordered_path.shape[0] >= 3:
            morphology = MorphologicalAnalyzer().analyze([ordered_path])
        else:
            morphology = None

        measurement_available = cv2.countNonZero(tooth_mask) > 0
        measurement_reason = ""
        distance = None
        distance_path = ""

        if measurement_available:

            print("=" * 60)
            print("STEP 5 : Distance")
            print("=" * 60)

            distance_path = output_dir / "distance.png"

            distance = measure_distance(
                canal_mask=canal_mask,
                tooth_mask=tooth_mask,
                centerline=centerline,
                output_path=str(distance_path),
            )

        else:

            print("=" * 60)
            print("STEP 5 : Distance Skipped")
            print("=" * 60)

            measurement_reason = (
                "No suitable tooth structure detected for distance measurement."
            )

        print("=" * 60)
        print("STEP 6 : Clinical Overlay")
        print("=" * 60)

        image = cv2.imread(image_path)

        clinical_overlay_path = output_dir / "clinical_overlay.png"

        overlay = OverlayGenerator().generate(
            original_image=image,
            canal_mask=canal_mask,
            tooth_mask=tooth_mask,
            centerline=centerline,
            distance=distance if measurement_available else None,
        )

        cv2.imwrite(str(clinical_overlay_path), overlay)

        print("Clinical Overlay Created")

        print("=" * 60)
        print("PIPELINE COMPLETED")
        print("=" * 60)

        return PipelineResult(
            success=True,
            message="Analysis completed successfully.",
            prediction=prediction,
            detection_summary=detection_summary,
            morphology=morphology,
            canal_mask=canal_mask,
            tooth_mask=tooth_mask,
            centerline=centerline,
            distance=distance,
            canal_mask_path=str(canal_mask_path),
            tooth_mask_path=str(tooth_mask_path),
            centerline_path=str(centerline_path),
            distance_path=str(distance_path),
            clinical_overlay_path=str(clinical_overlay_path),
            measurement_available=measurement_available,
            measurement_reason=measurement_reason,
        )
