import torch
import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name="efficientnet-b0",
    encoder_weights="imagenet",
    in_channels=3,
    classes=2,
)

x = torch.randn(1, 3, 512, 512)

y = model(x)

print("=" * 50)
print("SMP Model Loaded Successfully")
print("=" * 50)
print("Output Shape:", y.shape)