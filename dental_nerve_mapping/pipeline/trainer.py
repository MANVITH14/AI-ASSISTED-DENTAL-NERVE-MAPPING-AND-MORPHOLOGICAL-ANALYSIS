import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from pathlib import Path
import numpy as np
import time
import gc
import logging
from typing import Optional, Dict, Any

from ..utils.device import auto_device, get_amp_context

logger = logging.getLogger(__name__)


class ColabTrainer:
    def __init__(self, model, train_loader, val_loader, config, device=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device or auto_device()
        self.model = self.model.to(self.device)

        self.optimizer = self._build_optimizer()

        # Must be set before building scheduler (scheduler depends on self.num_epochs)
        self.num_epochs = config.get("num_epochs", 150)

        self.scheduler = self._build_scheduler()
        self.scaler = torch.amp.GradScaler(enabled=config.get("mixed_precision", False)
                                            and self.device.type == "cuda")

        self.checkpoint_dir = Path(config.get("checkpoint_dir", "checkpoints"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(config.get("log_dir", "logs"))
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.best_val = float("inf")
        self.patience = 0
        self.max_patience = config.get("early_stopping_patience", 20)
        self.accum_steps = config.get("gradient_accumulation_steps", 1)
        self.max_grad_norm = config.get("max_grad_norm", 1.0)
        self.save_top_k = config.get("save_top_k", 3)
        self.top_checkpoints = []

        if config.get("gradient_checkpointing", False):
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
                logger.info("Gradient checkpointing enabled")

    def _build_optimizer(self):
        lr = self.config.get("learning_rate", 0.001)
        wd = self.config.get("weight_decay", 0.0001)
        return torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)

    def _build_scheduler(self):
        train_batches = len(self.train_loader)
        if train_batches == 0:
            raise ValueError(
                "Training dataloader is empty (len(train_loader)==0). "
                "Check dataset size and DataLoader settings like drop_last/batch_size."
            )

        total_steps = self.num_epochs * train_batches
        warmup = self.config.get("warmup_epochs", 5) * train_batches

        return torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=self.config.get("learning_rate", 0.001),
            total_steps=total_steps,
            pct_start=warmup / total_steps,
            anneal_strategy="cos",
        )

    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        metrics = {}
        n_batches = 0

        amp_ctx = get_amp_context(self.device)

        for batch_idx, batch in enumerate(self.train_loader):
            images = batch["image"].to(self.device)
            targets = {k: v.to(self.device) for k, v in batch.items()
                       if k not in ("image", "image_path")}

            with amp_ctx:
                preds = self.model(images)
                loss_dict = self.model.get_loss(preds, targets)
                loss = loss_dict["total_loss"] / self.accum_steps

            self.scaler.scale(loss).backward()

            if (batch_idx + 1) % self.accum_steps == 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                if self.scheduler:
                    self.scheduler.step()

            total_loss += loss.item() * self.accum_steps
            for k, v in loss_dict.items():
                metrics[k] = metrics.get(k, 0.0) + v.item()
            n_batches += 1

        return {k: v / n_batches for k, v in {**metrics, "loss": total_loss / n_batches}.items()}

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        total_loss = 0.0
        metrics = {}
        n_batches = 0

        for batch in self.val_loader:
            images = batch["image"].to(self.device)
            targets = {k: v.to(self.device) for k, v in batch.items()
                       if k not in ("image", "image_path")}
            preds = self.model(images)
            loss_dict = self.model.get_loss(preds, targets)

            total_loss += loss_dict["total_loss"].item()
            for k, v in loss_dict.items():
                metrics[k] = metrics.get(k, 0.0) + v.item()
            n_batches += 1

        return {k: v / n_batches for k, v in {**metrics, "loss": total_loss / n_batches}.items()}

    def train(self):
        logger.info(f"Training on {self.device}, epochs={self.num_epochs}, "
                     f"batch_size={self.config.get('batch_size', 4)}")
        start_time = time.time()

        for epoch in range(self.num_epochs):
            t0 = time.time()
            train_m = self.train_epoch()
            val_m = self.validate()
            epoch_time = time.time() - t0

            logger.info(
                f"Epoch {epoch+1}/{self.num_epochs} | "
                f"Train: {train_m['loss']:.4f} | "
                f"Val: {val_m['loss']:.4f} | "
                f"LR: {self.optimizer.param_groups[0]['lr']:.2e} | "
                f"Time: {epoch_time:.1f}s"
            )

            self._save_checkpoint(val_m["loss"], epoch, is_best=False)

            if val_m["loss"] < self.best_val:
                self.best_val = val_m["loss"]
                self.patience = 0
                self._save_checkpoint(val_m["loss"], epoch, is_best=True)
            else:
                self.patience += 1

            if self.patience >= self.max_patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        total_time = (time.time() - start_time) / 60
        logger.info(f"Training complete in {total_time:.1f} min, "
                     f"best val loss: {self.best_val:.4f}")

    def _save_checkpoint(self, val_loss: float, epoch: int, is_best: bool = False):
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "val_loss": val_loss,
            "config": self.config,
        }

        if is_best:
            path = self.checkpoint_dir / "best_model.pth"
            torch.save(state, path)
            logger.info(f"Saved best model (val_loss={val_loss:.4f})")
        else:
            if self.save_top_k > 0:
                self.top_checkpoints.append((val_loss, epoch))
                self.top_checkpoints.sort(key=lambda x: x[0])
                if len(self.top_checkpoints) > self.save_top_k:
                    _, old_epoch = self.top_checkpoints.pop()
                    old_path = self.checkpoint_dir / f"epoch_{old_epoch+1}.pth"
                    if old_path.exists():
                        old_path.unlink()

                path = self.checkpoint_dir / f"epoch_{epoch+1}.pth"
                torch.save(state, path)

    def load_checkpoint(self, path: str):
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.scaler.load_state_dict(state["scaler_state_dict"])
        logger.info(f"Loaded checkpoint: {path} (epoch {state.get('epoch', 0)+1})")
