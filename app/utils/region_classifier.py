# app/utils/region_classifier.py
import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

log = logging.getLogger(__name__)

# --------------------------------------------------------------
# ResNet‑18 tiny head (4 classes)
# --------------------------------------------------------------
def _build_resnet(num_classes: int = 4):
    from torchvision.models import resnet18, ResNet18_Weights
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


_MODEL: Optional[nn.Module] = None
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])
_LABELS = ["printed", "handwritten", "table", "signature"]


def _load_classifier():
    global _MODEL
    if _MODEL is None:
        log.info("Loading region‑type classifier (ResNet‑18)…")
        _MODEL = _build_resnet(len(_LABELS)).to(_DEVICE).eval()
        ckpt = Path(__file__).parent / "pretrained" / "region_classifier_resnet18.pth"
        if not ckpt.is_file():
            from huggingface_hub import hf_hub_download
            ckpt = Path(
                hf_hub_download(
                    repo_id="AKshat/DocRegionClassifier",
                    filename="region_classifier_resnet18.pth",
                    cache_dir=str(ckpt.parent),
                )
            )
        _MODEL.load_state_dict(torch.load(ckpt, map_location=_DEVICE), strict=False)
        log.info("Region classifier ready")
    return _MODEL


def classify_region(pil_image: Image.Image) -> str:
    """
    Returns one of: printed | handwritten | table | signature
    """
    model = _load_classifier()
    tensor = _TRANSFORM(pil_image).unsqueeze(0).to(_DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        idx = logits.argmax(dim=1).item()
    return _LABELS[idx]
