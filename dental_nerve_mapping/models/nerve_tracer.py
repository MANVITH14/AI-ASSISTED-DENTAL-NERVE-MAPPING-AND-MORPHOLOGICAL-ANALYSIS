import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Dict

from .components import DoubleConv, EncoderBlock, DecoderBlock, ASPP, SEBlock


class DeepSupervisionHead(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 target_size: tuple):
        super().__init__()
        self.target_size = target_size
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.Upsample(size=target_size, mode="bilinear",
                         align_corners=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class AttentionUNet(nn.Module):
    def __init__(self, in_channels: int = 3,
                 out_channels: int = 2,
                 encoder_channels: list = None,
                 decoder_channels: list = None,
                 use_attention_gates: bool = True,
                 use_aspp: bool = True,
                 deep_supervision: bool = True,
                 dropout_rate: float = 0.1):
        super().__init__()
        if encoder_channels is None:
            encoder_channels = [64, 128, 256, 512]
        if decoder_channels is None:
            decoder_channels = [512, 256, 128, 64]

        self.deep_supervision = deep_supervision
        self.out_channels = out_channels

        self.enc1 = EncoderBlock(in_channels, encoder_channels[0],
                                  use_resblock=True, dropout_rate=dropout_rate)
        self.enc2 = EncoderBlock(encoder_channels[0], encoder_channels[1],
                                  use_resblock=True, dropout_rate=dropout_rate)
        self.enc3 = EncoderBlock(encoder_channels[1], encoder_channels[2],
                                  use_resblock=True, dropout_rate=dropout_rate)
        self.enc4 = EncoderBlock(encoder_channels[2], encoder_channels[3],
                                  use_resblock=True, dropout_rate=dropout_rate)

        bridge_ch = encoder_channels[3]
        if use_aspp:
            self.bridge = ASPP(bridge_ch, bridge_ch)
        else:
            self.bridge = DoubleConv(bridge_ch, bridge_ch)

        self.dec4 = DecoderBlock(bridge_ch, decoder_channels[0],
                                  use_attention=use_attention_gates,
                                  dropout_rate=dropout_rate)
        self.dec3 = DecoderBlock(decoder_channels[0], decoder_channels[1],
                                  use_attention=use_attention_gates,
                                  dropout_rate=dropout_rate)
        self.dec2 = DecoderBlock(decoder_channels[1], decoder_channels[2],
                                  use_attention=use_attention_gates,
                                  dropout_rate=dropout_rate)
        self.dec1 = DecoderBlock(decoder_channels[2], decoder_channels[3],
                                  use_attention=use_attention_gates,
                                  dropout_rate=dropout_rate)

        self.se = SEBlock(decoder_channels[3])

        self.seg_head = nn.Sequential(
            nn.Conv2d(decoder_channels[3], 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, out_channels, 1),
        )

        self.centerline_head = nn.Sequential(
            nn.Conv2d(decoder_channels[3], 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 1, 1),
        )

        if deep_supervision:
            self.ds_heads = nn.ModuleList([
                DeepSupervisionHead(decoder_channels[0], out_channels,
                                     (64, 64)),
                DeepSupervisionHead(decoder_channels[1], out_channels,
                                     (128, 128)),
                DeepSupervisionHead(decoder_channels[2], out_channels,
                                     (256, 256)),
                DeepSupervisionHead(decoder_channels[3], out_channels,
                                     (512, 512)),
            ])
            self.ds_weights = [0.1, 0.2, 0.3, 0.4]

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                         nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        s1, p1 = self.enc1(x)
        s2, p2 = self.enc2(p1)
        s3, p3 = self.enc3(p2)
        s4, p4 = self.enc4(p3)

        b = self.bridge(p4)

        d4 = self.dec4(b, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        d1 = self.se(d1)

        seg = self.seg_head(d1)
        centerline = self.centerline_head(d1)

        result = {
            "segmentation": seg,
            "centerline": centerline,
            "features": d1,
        }

        if self.deep_supervision and self.training:
            ds_outputs = []
            for idx, head in enumerate(self.ds_heads):
                decoder_feat = [d4, d3, d2, d1][idx]
                ds_out = head(decoder_feat)
                ds_outputs.append(ds_out)
            result["deep_supervision"] = ds_outputs

        return result

    def get_loss(self, predictions: Dict, targets: Dict,
                 segmentation_weight: float = 1.0,
                 centerline_weight: float = 2.0,
                 ds_weights: Optional[List[float]] = None) -> Dict[str, torch.Tensor]:
        pred_seg = predictions["segmentation"]
        target_seg = targets["mask"]

        if target_seg.shape[1] == 1:
            target_onehot = torch.zeros_like(pred_seg)
            target_onehot[:, 0] = 1 - target_seg.squeeze(1)
            target_onehot[:, 1] = target_seg.squeeze(1)
            target_seg = target_onehot

        bce = F.cross_entropy(pred_seg, target_seg.argmax(dim=1), reduction="mean")

        softmax_pred = F.softmax(pred_seg, dim=1)[:, 1]
        pred_flat = softmax_pred.contiguous().view(-1)
        target_flat = target_seg[:, 1].contiguous().view(-1)
        smooth = 1e-6
        intersection = (pred_flat * target_flat).sum()
        dice = 1 - (2. * intersection + smooth) / (
            pred_flat.sum() + target_flat.sum() + smooth
        )

        seg_loss = bce + dice

        pred_ctr = predictions["centerline"]
        target_ctr = targets.get("centerline", None)
        ctr_loss = torch.tensor(0.0, device=pred_seg.device)
        if target_ctr is not None:
            ctr_loss = F.binary_cross_entropy_with_logits(pred_ctr, target_ctr)

        ds_loss = torch.tensor(0.0, device=pred_seg.device)
        if "deep_supervision" in predictions and ds_weights is not None:
            for idx, ds_out in enumerate(predictions["deep_supervision"]):
                target_ds = F.interpolate(
                    target_seg if target_seg.shape[1] == 1 else
                    target_onehot,
                    size=ds_out.shape[2:],
                    mode="bilinear", align_corners=True,
                )
                ds_bce = F.cross_entropy(
                    ds_out,
                    target_ds.argmax(dim=1) if target_ds.shape[1] > 1
                    else target_ds.squeeze(1).long()
                )
                ds_loss += ds_weights[idx] * ds_bce

        total = (segmentation_weight * seg_loss
                 + centerline_weight * ctr_loss
                 + ds_loss)

        return {
            "total_loss": total,
            "bce_loss": bce,
            "dice_loss": dice,
            "centerline_loss": ctr_loss,
            "deep_supervision_loss": ds_loss,
        }

    @torch.no_grad()
    def predict_segmentation(self, image: torch.Tensor) -> Dict:
        self.eval()
        output = self.forward(image)
        seg_logits = output["segmentation"]
        seg_probs = F.softmax(seg_logits, dim=1)
        nerve_prob = seg_probs[:, 1]
        ctr_prob = torch.sigmoid(output["centerline"])

        return {
            "segmentation": seg_probs.cpu().numpy(),
            "nerve_probability": nerve_prob.cpu().numpy(),
            "centerline": ctr_prob.cpu().numpy(),
        }
