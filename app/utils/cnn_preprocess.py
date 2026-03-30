# app/utils/cnn_preprocess.py
import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image

log = logging.getLogger(__name__)

# --------------------------------------------------------------
# Tiny U‑Net (2× upscale + denoise)
# --------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)


class SmallUNet(nn.Module):
    def __init__(self, base_channels: int = 32):
        super().__init__()
        self.enc1 = ConvBlock(3, base_channels)
        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.pool = nn.MaxPool2d(2)

        self.dec1 = ConvBlock(base_channels * 2, base_channels)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.final = nn.Conv2d(base_channels, 3, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        d = self.dec1(self.up(e2)) + e1
        return torch.sigmoid(self.final(d))


_MODEL: Optional[nn.Module] = None
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _load_model() -> nn.Module:
    global _MODEL
    if _MODEL is None:
        log.info("Loading CNN pre‑processor (SmallUNet)…")
        _MODEL = SmallUNet().to(_DEVICE).eval()
        ckpt = Path(__file__).parent / "pretrained" / "docsr_u2net.pth"
        if not ckpt.is_file():
            try:
                from huggingface_hub import hf_hub_download
                ckpt = Path(
                    hf_hub_download(
                        repo_id="AKshat/DocSR-U2Net",
                        filename="docsr_u2net.pth",
                        cache_dir=str(ckpt.parent),
                    )
                )
                log.info(f"Downloaded U‑Net checkpoint to {ckpt}")
            except Exception as exc:
                log.warning(f"Could not download U‑Net checkpoint: {exc}")
                # Fallback to identity model
                _MODEL = nn.Identity().to(_DEVICE)
                return _MODEL
        
        try:
            state = torch.load(ckpt, map_location=_DEVICE)
            _MODEL.load_state_dict(state, strict=False)
            log.info("CNN pre‑processor ready")
        except Exception as exc:
            log.error(f"Failed to load U‑Net weights: {exc}")
            _MODEL = nn.Identity().to(_DEVICE)
    return _MODEL


def enhance_image(pil_image: Image.Image) -> Image.Image:
    """Run the tiny U‑Net on a Pillow image."""
    model = _load_model()
    tensor = TF.to_tensor(pil_image).unsqueeze(0).to(_DEVICE)   # [1,3,H,W]
    with torch.no_grad():
        out = model(tensor).squeeze(0).cpu()
    return TF.to_pil_image(out.clamp(0, 1))
