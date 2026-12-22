import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Dict


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int,
                 stride: int = 1, dropout_rate: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return self.dropout(out)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels: int, out_channels: int,
                 stride: int = 1, dropout_rate: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * 4, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * 4)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels * 4:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * 4, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels * 4),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return self.dropout(out)


class HighResolutionModule(nn.Module):
    def __init__(self, num_branches: int, blocks: List[int],
                 num_channels: List[int], fuse_method: str = "sum",
                 dropout_rate: float = 0.0):
        super().__init__()
        self.num_branches = num_branches
        self.fuse_method = fuse_method

        self.branches = nn.ModuleList()
        for i in range(num_branches):
            branch = nn.Sequential()
            for j in range(blocks[i]):
                branch.add_module(
                    f"block_{j}",
                    BasicBlock(num_channels[i], num_channels[i],
                               dropout_rate=dropout_rate)
                )
            self.branches.append(branch)

        self.fuse_layers = nn.ModuleList()
        for i in range(num_branches):
            fuse_layer = nn.ModuleList()
            for j in range(num_branches):
                if i == j:
                    fuse_layer.append(nn.Identity())
                elif j > i:
                    conv = nn.Conv2d(num_channels[j], num_channels[i],
                                     1, 1, 0, bias=False)
                    bn = nn.BatchNorm2d(num_channels[i])
                    fuse_layer.append(nn.Sequential(conv, bn))
                else:
                    convs = []
                    for k in range(i - j):
                        if k == i - j - 1:
                            conv = nn.Conv2d(num_channels[j], num_channels[i],
                                             3, 2, 1, bias=False)
                            bn = nn.BatchNorm2d(num_channels[i])
                            convs.append(nn.Sequential(conv, bn))
                        else:
                            conv = nn.Conv2d(num_channels[j], num_channels[j],
                                             3, 2, 1, bias=False)
                            bn = nn.BatchNorm2d(num_channels[j])
                            convs.append(nn.Sequential(conv, bn, nn.ReLU()))
                    fuse_layer.append(nn.Sequential(*convs))
            self.fuse_layers.append(fuse_layer)

        self.relu = nn.ReLU()

    def forward(self, x: List[torch.Tensor]) -> List[torch.Tensor]:
        out = []
        for i in range(self.num_branches):
            out.append(self.branches[i](x[i]))

        x_fused = []
        for i in range(len(out)):
            fused = []
            for j in range(len(out)):
                if j > i:
                    fused.append(self._upsample(self.fuse_layers[i][j](out[j]),
                                                 out[i]))
                else:
                    fused.append(self.fuse_layers[i][j](out[j]))
            x_fused.append(self.relu(sum(fused)))
        return x_fused

    @staticmethod
    def _upsample(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=target.shape[2:], mode="bilinear",
                              align_corners=True)


class StageTransition(nn.Module):
    def __init__(self, in_channels: List[int], out_channels: List[int]):
        super().__init__()
        self.transitions = nn.ModuleList()
        for i in range(len(out_channels)):
            if i < len(in_channels):
                if in_channels[i] != out_channels[i]:
                    conv = nn.Conv2d(in_channels[i], out_channels[i], 3, 1, 1, bias=False)
                    bn = nn.BatchNorm2d(out_channels[i])
                    self.transitions.append(nn.Sequential(conv, bn, nn.ReLU()))
                else:
                    self.transitions.append(nn.Identity())
            else:
                conv = nn.Conv2d(in_channels[-1], out_channels[i], 3, 2, 1, bias=False)
                bn = nn.BatchNorm2d(out_channels[i])
                self.transitions.append(nn.Sequential(conv, bn, nn.ReLU()))

    def forward(self, x: List[torch.Tensor]) -> List[torch.Tensor]:
        return [t(x[i] if i < len(x) else x[-1])
                for i, t in enumerate(self.transitions)]


class HRNetLandmarkDetector(nn.Module):
    def __init__(self, width: int = 18, num_landmarks: int = 15,
                 dropout_rate: float = 0.1):
        super().__init__()
        self.num_landmarks = num_landmarks
        channels = [width, width * 2, width * 4, width * 8]

        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )

        self.layer1 = nn.Sequential(
            Bottleneck(64, 64, dropout_rate=dropout_rate),
            Bottleneck(256, 64, dropout_rate=dropout_rate),
            Bottleneck(256, 64, dropout_rate=dropout_rate),
            Bottleneck(256, 64, dropout_rate=dropout_rate),
        )

        self.transition1 = StageTransition([256], [channels[0], channels[1]])

        self.stage2 = HighResolutionModule(
            num_branches=2,
            blocks=[4, 4],
            num_channels=[channels[0], channels[1]],
            dropout_rate=dropout_rate,
        )

        self.transition2 = StageTransition(
            [channels[0], channels[1]],
            [channels[0], channels[1], channels[2]],
        )

        self.stage3 = HighResolutionModule(
            num_branches=3,
            blocks=[4, 4, 4],
            num_channels=[channels[0], channels[1], channels[2]],
            dropout_rate=dropout_rate,
        )

        self.transition3 = StageTransition(
            [channels[0], channels[1], channels[2]],
            [channels[0], channels[1], channels[2], channels[3]],
        )

        self.stage4 = HighResolutionModule(
            num_branches=4,
            blocks=[4, 4, 4, 4],
            num_channels=[channels[0], channels[1], channels[2], channels[3]],
            dropout_rate=dropout_rate,
        )

        last_ch = sum(channels)

        self.heatmap_head = nn.Sequential(
            nn.Conv2d(last_ch, last_ch // 2, 1, bias=False),
            nn.BatchNorm2d(last_ch // 2),
            nn.ReLU(),
            nn.Conv2d(last_ch // 2, num_landmarks, 1),
        )

        self.coord_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(last_ch, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_landmarks * 2),
            nn.Sigmoid(),
        )

        self.conf_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(last_ch, 64),
            nn.ReLU(),
            nn.Linear(64, num_landmarks),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                         nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.001)
                nn.init.constant_(m.bias, 0)

    def load_pretrained_backbone(self, state_dict: dict, strict: bool = False):
        stem_keys = {k: v for k, v in state_dict.items() if "stem" in k}
        if stem_keys:
            self.stem.load_state_dict(stem_keys, strict=False)

    def _fuse_stages(self, x: List[torch.Tensor]) -> torch.Tensor:
        fused = []
        target_size = x[0].shape[2:]
        for i, feat in enumerate(x):
            if feat.shape[2:] != target_size:
                feat = F.interpolate(feat, size=target_size,
                                      mode="bilinear", align_corners=True)
            fused.append(feat)
        return torch.cat(fused, dim=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.stem(x)
        x = self.layer1(x)

        # transition1 expects List[Tensor] and returns List[Tensor]
        # Do not wrap the output again, otherwise later convs receive lists.
        x = self.transition1([x])
        x = self.stage2(x)
        x = self.transition2(x)
        x = self.stage3(x)
        x = self.transition3(x)
        x = self.stage4(x)

        fused = self._fuse_stages(x)
        heatmaps = self.heatmap_head(fused)
        coords = self.coord_head(fused).view(-1, self.num_landmarks, 2)
        confidence = self.conf_head(fused)

        return {
            "heatmaps": heatmaps,
            "coordinates": coords,
            "confidence": confidence,
            "features": fused,
        }

    def get_loss(self, predictions: Dict, targets: Dict,
                 heatmap_weight: float = 1.0,
                 coord_weight: float = 0.1,
                 confidence_weight: float = 0.05,
                 oks_sigma: float = 0.1) -> Dict[str, torch.Tensor]:
        pred_heatmaps = predictions["heatmaps"]
        target_heatmaps = targets["heatmaps"]
        valid_mask = targets.get(
            "valid_mask",
            torch.ones_like(pred_heatmaps[:, 0:1])
        )

        # Ensure target heatmap resolution matches prediction heatmap resolution
        if target_heatmaps.shape[-2:] != pred_heatmaps.shape[-2:]:
            target_heatmaps = F.interpolate(
                target_heatmaps,
                size=pred_heatmaps.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        hm_loss = F.mse_loss(
            pred_heatmaps * valid_mask.unsqueeze(-1).unsqueeze(-1),
            target_heatmaps * valid_mask.unsqueeze(-1).unsqueeze(-1),
        )

        pred_coords = predictions["coordinates"]
        target_coords = targets.get("landmarks", None)
        coord_loss = torch.tensor(0.0, device=pred_heatmaps.device)
        if target_coords is not None:
            c_mask = targets.get("valid_mask",
                                  torch.ones(self.num_landmarks,
                                              device=pred_heatmaps.device)).bool()
            if c_mask.any():
                coord_loss = F.mse_loss(
                    pred_coords[c_mask], target_coords[c_mask]
                )

        pred_conf = predictions["confidence"]
        target_hms = target_heatmaps.view(target_heatmaps.shape[0],
                                           target_heatmaps.shape[1], -1)
        target_conf = target_hms.max(dim=2)[0].detach()
        conf_loss = F.mse_loss(pred_conf, target_conf)

        total = (heatmap_weight * hm_loss
                 + coord_weight * coord_loss
                 + confidence_weight * conf_loss)

        return {
            "total_loss": total,
            "heatmap_loss": hm_loss,
            "coord_loss": coord_loss,
            "confidence_loss": conf_loss,
        }

    @torch.no_grad()
    def predict_landmarks(self, image: torch.Tensor,
                           confidence_threshold: float = 0.5) -> Dict:
        self.eval()
        output = self.forward(image)
        heatmaps = output["heatmaps"]
        coords = output["coordinates"]
        batch_landmarks, batch_scores = [], []

        for b in range(coords.shape[0]):
          img_landmarks = []
        img_scores = []
        for c in range(self.num_landmarks):

         x = float(coords[b, c, 0].cpu()) * image.shape[-1]
         y = float(coords[b, c, 1].cpu()) * image.shape[-2]

        score = float(output["confidence"][b, c].cpu())

        if score >= confidence_threshold:
            img_landmarks.append([x, y])
        else:
            img_landmarks.append(None)

        img_scores.append(score)
        batch_landmarks.append(img_landmarks)
        batch_scores.append(img_scores)
        return {
            "landmarks": batch_landmarks,
            "confidence": batch_scores,
            "heatmaps": heatmaps.cpu().numpy(),
        }
