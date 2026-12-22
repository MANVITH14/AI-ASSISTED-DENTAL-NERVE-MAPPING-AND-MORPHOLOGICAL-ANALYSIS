import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


class SMPUNet(nn.Module):
    """
    Segmentation Models PyTorch wrapper.

    This class behaves like the existing AttentionUNet so that
    trainer.py, inference.py and metrics.py do not need changes.
    """

    def __init__(
        self,
        encoder_name="efficientnet-b0",
        encoder_weights="imagenet",
        in_channels=3,
        out_classes=2,
    ):
        super().__init__()

        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=out_classes,
        )

    def forward(self, x):

        logits = self.model(x)

        return {
            "segmentation": logits
        }

    def get_loss(self, predictions, targets):

        pred = predictions["segmentation"]
        target = targets["mask"]

        if target.shape[1] == 1:

            target_onehot = torch.zeros_like(pred)

            target_onehot[:, 0] = 1 - target.squeeze(1)

            target_onehot[:, 1] = target.squeeze(1)

            target = target_onehot

        ce = F.cross_entropy(
            pred,
            target.argmax(dim=1),
        )

        prob = F.softmax(pred, dim=1)[:, 1]

        gt = target[:, 1]

        smooth = 1e-6

        intersection = (prob * gt).sum()

        dice = 1 - (
            (2 * intersection + smooth)
            /
            (prob.sum() + gt.sum() + smooth)
        )

        total = ce + dice

        return {

            "total_loss": total,

            "cross_entropy": ce,

            "dice_loss": dice

        }

    @torch.no_grad()
    def predict_segmentation(self, image):

        self.eval()

        output = self.forward(image)

        logits = output["segmentation"]

        probs = F.softmax(logits, dim=1)

        return {

            "segmentation": probs.cpu().numpy(),

            "nerve_probability": probs[:, 1].cpu().numpy()

        }