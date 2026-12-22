import torch
import torch.nn as nn
import logging
from typing import Optional, Dict, Any, List, Tuple

logger = logging.getLogger(__name__)


class PretrainedModelHub:
    MODEL_REGISTRY = {}

    def __init__(self, device: torch.device):
        self.device = device
        self.loaded_models = {}

    def list_available(self) -> List[str]:
        return list(self.MODEL_REGISTRY.keys())

    def load(self, model_key: str, **kwargs) -> nn.Module:
        if model_key in self.loaded_models:
            return self.loaded_models[model_key]

        loader = self.MODEL_REGISTRY.get(model_key)
        if loader is None:
            raise ValueError(
                f"Unknown model '{model_key}'. Available: {self.list_available()}"
            )
        logger.info(f"Loading pretrained model: {model_key}")
        model = loader(self.device, **kwargs)
        self.loaded_models[model_key] = model
        return model

    def unload(self, model_key: str):
        if model_key in self.loaded_models:
            del self.loaded_models[model_key]
            torch.cuda.empty_cache()
            logger.info(f"Unloaded {model_key}")

    def unload_all(self):
        self.loaded_models.clear()
        torch.cuda.empty_cache()


def _load_sam(device: torch.device, model_type: str = "vit_b", **kwargs) -> nn.Module:
    try:
        from segment_anything import sam_model_registry
        model = sam_model_registry[model_type](checkpoint=None)
        logger.info("SAM model loaded (uninitialized)")
        return model.to(device)
    except ImportError:
        logger.warning("segment_anything not installed, loading from transformers")
        from transformers import SamModel
        model = SamModel.from_pretrained("facebook/sam-vit-base")
        return model.to(device)


def _load_detr(device: torch.device, **kwargs) -> nn.Module:
    from transformers import AutoModelForObjectDetection
    model = AutoModelForObjectDetection.from_pretrained(
        "facebook/detr-resnet-50", **kwargs
    )
    return model.to(device)


def _load_dinov2(device: torch.device, **kwargs) -> nn.Module:
    from transformers import AutoModel
    model = AutoModel.from_pretrained("facebook/dinov2-base", **kwargs)
    return model.to(device)


PretrainedModelHub.MODEL_REGISTRY.update({
    "sam": _load_sam,
    "detr": _load_detr,
    "dinov2": _load_dinov2,
})


def create_pretrained_backbone(backbone_name: str,
                                num_landmarks: int,
                                device: torch.device) -> nn.Module:
    from ..models.landmark_detector import HRNetLandmarkDetector

    if backbone_name == "hrnet_w18":
        model = HRNetLandmarkDetector(
            width=18,
            num_landmarks=num_landmarks,
        )
    elif backbone_name == "hrnet_w32":
        model = HRNetLandmarkDetector(
            width=32,
            num_landmarks=num_landmarks,
        )
    else:
        logger.warning(f"Unknown backbone {backbone_name}, defaulting to HRNet-W18")
        model = HRNetLandmarkDetector(
            width=18,
            num_landmarks=num_landmarks,
        )

    url_map = {
        "hrnet_w18": "https://github.com/HRNet/HRNet-Image-Classification"
                     "/releases/download/1.0/hrnet_w18.pth",
        "hrnet_w32": "https://github.com/HRNet/HRNet-Image-Classification"
                     "/releases/download/1.0/hrnet_w32.pth",
    }

    if backbone_name in url_map:
        try:
            state = torch.hub.load_state_dict_from_url(
                url_map[backbone_name],
                map_location=device,
                check_hash=False,
                progress=True,
            )
            model.load_pretrained_backbone(state, strict=False)
            logger.info(f"Loaded pretrained backbone: {backbone_name}")
        except Exception as e:
            logger.warning(f"Could not load pretrained backbone {backbone_name}: {e}")

    return model.to(device)


def get_public_dental_datasets() -> Dict[str, Dict[str, Any]]:
    return {
        "dentex": {
            "url": "https://zenodo.org/records/7152151",
            "description": "DENTEX Challenge - Dental enumeration & pathology",
            "tasks": ["enumeration", "landmark", "segmentation"],
            "format": "COCO",
        },
        "ufba_uesc": {
            "url": "https://github.com/carolinenpontes/OPG-Dataset",
            "description": "Brazilian OPG dataset with anatomical landmarks",
            "tasks": ["landmark"],
            "format": "custom",
        },
        "tufts_dental": {
            "url": "https://tufts.app.box.com/v/TuftsDentalDatabase",
            "description": "Tufts Dental Database - periapical X-rays",
            "tasks": ["classification", "segmentation"],
            "format": "custom",
        },
        "panoramic_dental": {
            "url": "https://www.kaggle.com/datasets/medali/panoramic-dental-xrays",
            "description": "Panoramic dental X-ray dataset on Kaggle",
            "tasks": ["anatomy"],
            "format": "image_only",
        },
    }
