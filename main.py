#!/usr/bin/env python3
import argparse
import yaml
import json
import logging
import sys
import torch
from pathlib import Path
from typing import Dict, Any, Optional

from dental_nerve_mapping.pipeline import DentalNerveMappingPipeline, PipelineResult
from dental_nerve_mapping.pipeline.pseudo_labeler import PseudoLabeler
from dental_nerve_mapping.models.landmark_detector import HRNetLandmarkDetector
from dental_nerve_mapping.models.nerve_tracer import AttentionUNet
from dental_nerve_mapping.data.convert_dataset import (
    convert_annotations, auto_detect_format
)
from dental_nerve_mapping.utils.device import auto_device, device_summary


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("main")


def load_config(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def cmd_predict(args, config):
    device = auto_device()
    logger.info(f"Device: {device_summary(device)}")

    pipeline = DentalNerveMappingPipeline(
        device=device,
        target_size=tuple(config["model"]["image_size"]),
        num_landmarks=config["model"]["num_landmarks"],
        landmark_names=config["model"]["landmark_names"],
        pixel_spacing_mm=config["morphological_analysis"]["pixel_spacing_mm"],
        confidence_threshold=config["landmark_detection"]["confidence_threshold"],
        roi_margin=config["nerve_tracing"]["roi_margin"],
        output_dir=args.output_dir,
    )

    if args.landmark_checkpoint:
     pipeline.load_models(
        args.landmark_checkpoint,
        args.nerve_checkpoint or ""
    )

    if args.image:
        result = pipeline.process_and_report(
            args.image, patient_id=args.patient_id,
        )
        logger.info(f"Processed {args.image} in {result.processing_time_ms:.0f}ms")

    elif args.image_dir:
        image_dir = Path(args.image_dir)
        exts = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]
        paths = []
        for ext in exts:
            paths.extend(image_dir.glob(f"*{ext}"))
            paths.extend(image_dir.glob(f"*{ext.upper()}"))

        logger.info(f"Found {len(paths)} images in {args.image_dir}")
        for img_path in sorted(paths):
            try:
                pipeline.process_and_report(
                    str(img_path), patient_id=args.patient_id,
                    base_name=img_path.stem,
                )
            except Exception as e:
                logger.error(f"Error processing {img_path}: {e}")
                continue


def cmd_pseudolabel(args, config):
    device = auto_device()
    logger.info(f"Device: {device_summary(device)}")

    lm_model = HRNetLandmarkDetector(
        width=config["model"].get("hrnet_config", {}).get("width", 18),
        num_landmarks=config["model"]["num_landmarks"],
    )
    if args.landmark_checkpoint:
        state = torch.load(args.landmark_checkpoint, map_location=device)
        lm_model.load_state_dict(state.get("model_state_dict", state), strict=False)
        logger.info(f"Loaded landmark model from {args.landmark_checkpoint}")

    nerve_model = None
    if args.nerve_checkpoint:
        nerve_model = AttentionUNet(
            in_channels=3, out_channels=2, deep_supervision=False
        )
        state = torch.load(args.nerve_checkpoint, map_location=device)
        nerve_model.load_state_dict(state.get("model_state_dict", state), strict=False)
        logger.info(f"Loaded nerve model from {args.nerve_checkpoint}")

    labeler = PseudoLabeler(
        landmark_model=lm_model,
        nerve_model=nerve_model,
        device=device,
        target_size=tuple(config["model"]["image_size"]),
        confidence_threshold=config["pseudo_labeling"]["confidence_threshold"],
        num_augmentations=config["pseudo_labeling"]["num_augmentations"],
    )

    image_dir = Path(args.image_dir)
    exts = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]
    paths = []
    for ext in exts:
        paths.extend(image_dir.glob(f"*{ext}"))
        paths.extend(image_dir.glob(f"*{ext.upper()}"))

    out = config["paths"].get("pseudolabel_dir", "data/pseudo_labels")
    Path(out).mkdir(parents=True, exist_ok=True)

    labeler.generate_pseudo_labels(
        [str(p) for p in sorted(paths)],
        output_path=str(Path(out) / "pseudo_labels.json"),
    )
    logger.info(f"Pseudo-labels saved to {out}/pseudo_labels.json")


def cmd_convert(args, config):
    fmt = args.format or auto_detect_format(args.annotation)
    logger.info(f"Detected format: {fmt}")
    convert_annotations(
        args.annotation,
        args.image_dir,
        args.output or config["paths"].get("train_annotations",
                                            "data/annotations/train.json"),
        fmt,
    )


def cmd_train(args, config):
    from train import main as train_main
    sys.argv = ["train.py", "--config", args.config, "--model", args.model]
    train_main()


def main():
    parser = argparse.ArgumentParser(
        description="Dental Nerve Mapping & Morphological Analysis"
    )
    parser.add_argument("--config", default="configs/config.yaml",
                        help="Config file path")

    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("predict", help="Run inference")
    p.add_argument("--image", help="Single image")
    p.add_argument("--image-dir", help="Directory of images")
    p.add_argument("--landmark-checkpoint")
    p.add_argument("--nerve-checkpoint")
    p.add_argument("--output-dir", default="output")
    p.add_argument("--patient-id", default="unknown")

    p = sub.add_parser("pseudolabel", help="Generate pseudo-labels")
    p.add_argument("--image-dir", required=True)
    p.add_argument("--landmark-checkpoint")
    p.add_argument("--nerve-checkpoint")

    p = sub.add_parser("convert", help="Convert dataset format")
    p.add_argument("--annotation", required=True)
    p.add_argument("--image-dir", required=True)
    p.add_argument("--output")
    p.add_argument("--format", choices=["coco", "labelme", "custom"])

    p = sub.add_parser("train", help="Train a model")
    p.add_argument("--model", choices=["landmark", "nerve", "all"],
                    default="all")

    args = parser.parse_args()
    config = load_config(args.config)

    commands = {
        "predict": cmd_predict,
        "pseudolabel": cmd_pseudolabel,
        "convert": cmd_convert,
        "train": cmd_train,
    }
    commands[args.command](args, config)


if __name__ == "__main__":
    main()
