import argparse
import yaml
import logging
import torch
import sys
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Any

from dental_nerve_mapping.models.landmark_detector import HRNetLandmarkDetector
from dental_nerve_mapping.models.smp_unet import SMPUNet
from dental_nerve_mapping.data.dataset import DentalLandmarkDataset, NerveTracingDataset
from dental_nerve_mapping.pipeline.trainer import ColabTrainer
from dental_nerve_mapping.utils.metrics import evaluate_landmark_model, evaluate_nerve_model
from dental_nerve_mapping.utils.device import auto_device, device_summary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("train")


def load_config(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def get_dataloaders(config: Dict[str, Any], model_type: str = "landmark"):
    ts = tuple(config["model"]["image_size"])
    bs = config["training"]["batch_size"]
    nw = config["training"]["num_workers"]

    if model_type == "landmark":
        train_ds = DentalLandmarkDataset(
            config["paths"]["train_annotations"],
            config["paths"]["raw_data_dir"],
            target_size=ts,
            num_landmarks=config["model"]["num_landmarks"],
            heatmap_sigma=config["landmark_detection"]["heatmap_sigma"],
            augmentation=config["data"]["augmentation"],
            is_training=True,
        )
        val_ds = DentalLandmarkDataset(
            config["paths"]["val_annotations"],
            config["paths"]["raw_data_dir"],
            target_size=ts,
            num_landmarks=config["model"]["num_landmarks"],
            heatmap_sigma=config["landmark_detection"]["heatmap_sigma"],
            augmentation=False,
            is_training=False,
        )
    else:
        train_ds = NerveTracingDataset(
            config["paths"]["train_annotations"],
            config["paths"]["raw_data_dir"],
            target_size=ts,
            augmentation=config["data"]["augmentation"],
            is_training=True,
        )
        val_ds = NerveTracingDataset(
            config["paths"]["val_annotations"],
            config["paths"]["raw_data_dir"],
            target_size=ts,
            augmentation=False,
            is_training=False,
        )

    logger.info(f"Train: {len(train_ds)} | Val: {len(val_ds)}")
    drop_last = len(train_ds) >= bs
    logger.info(f"Landmark batch_size={bs} | drop_last={drop_last}")
    train_loader = DataLoader(train_ds, bs, shuffle=True,
                               num_workers=nw, pin_memory=True, drop_last=drop_last)
    val_loader = DataLoader(val_ds, bs, shuffle=False,
                             num_workers=nw, pin_memory=True, drop_last=False)
    return train_loader, val_loader


def train_landmark(config):
    logger.info("=" * 50)
    logger.info("Training HRNet Landmark Detector")
    logger.info("=" * 50)

    train_loader, val_loader = get_dataloaders(config, "landmark")
    hr_cfg = config["model"].get("hrnet_config", {})

    model = HRNetLandmarkDetector(
        width=hr_cfg.get("width", 18),
        num_landmarks=config["model"]["num_landmarks"],
        dropout_rate=config["model"]["dropout_rate"],
    )

    device = auto_device()
    logger.info(f"Device: {device_summary(device)}")
    logger.info(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    trainer = ColabTrainer(model, train_loader, val_loader,
                            config=config["training"], device=device)
    trainer.train()

    logger.info("Evaluating...")
    metrics = evaluate_landmark_model(model, val_loader, device)
    logger.info(f"MRE={metrics['mean_mre']:.4f} "
                f"SDR@1mm={metrics['mean_sdr_1mm']:.3f} "
                f"SDR@2mm={metrics['mean_sdr_2mm']:.3f} "
                f"SDR@3mm={metrics['mean_sdr_3mm']:.3f}")


def train_nerve(config):
    logger.info("=" * 50)
    logger.info("Training SMP U-Net Nerve Tracer")
    logger.info("=" * 50)

    train_loader, val_loader = get_dataloaders(config, "nerve")

    from dental_nerve_mapping.models.smp_unet import SMPUNet

    model = SMPUNet(
        encoder_name="efficientnet-b0",
        encoder_weights="imagenet",
        in_channels=3,
        out_classes=2,
    )

    device = auto_device()
    logger.info(f"Device: {device_summary(device)}")
    logger.info(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    trainer = ColabTrainer(
        model,
        train_loader,
        val_loader,
        config=config["training"],
        device=device,
    )

    trainer.train()

    logger.info("Evaluating...")

    metrics = evaluate_nerve_model(
        model,
        val_loader,
        device,
    )

    logger.info(
        f"Dice={metrics['mean_dice']:.4f} "
        f"IoU={metrics['mean_iou']:.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description="Train Dental Nerve Mapping Models")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", choices=["landmark", "nerve", "all"], default="all")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.model in ("landmark", "all"):
        train_landmark(config)
    if args.model in ("nerve", "all"):
        train_nerve(config)

    logger.info("Training complete")


if __name__ == "__main__":
    main()
