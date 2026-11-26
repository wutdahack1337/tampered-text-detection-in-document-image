"""LightweightDTD model definition, checkpoint loading, and image inference."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = (588, 588)

CLASS_NAMES = [
    "edge_artifacts",
    "unnatural_texture",
    "inconsistent_alignment",
    "inconsistent_font",
    "lack_of_integration",
    "text_incoherence",
]
NUM_CLASSES = len(CLASS_NAMES)

CLASS_DESCRIPTIONS_VI = {
    "edge_artifacts": "Nhiễu / răng cưa viền chữ (Edge Artifacts)",
    "unnatural_texture": "Kết cấu bề mặt bất thường (Unnatural Texture)",
    "inconsistent_alignment": "Lệch hàng / căn lề bất nhất (Inconsistent Alignment)",
    "inconsistent_font": "Khác font / nét chữ không đồng nhất (Inconsistent Font)",
    "lack_of_integration": "Thiếu hòa trộn với nền tài liệu (Lack of Integration)",
    "text_incoherence": "Nội dung / ngữ cảnh chữ bất hợp lý (Text Incoherence)",
}

DEFAULT_CHECKPOINT_PATH = (
    Path(__file__).resolve().parent.parent / "checkpoints" / "best_model_multi_label.pth"
)

# Piecewise linear RGB stops approximating Matplotlib's "inferno" colormap.
_INFERNO_STOPS = np.array(
    [
        [0, 0, 4],
        [40, 11, 84],
        [101, 21, 110],
        [159, 42, 99],
        [212, 72, 66],
        [245, 125, 21],
        [250, 193, 39],
        [252, 255, 164],
    ],
    dtype=np.float32,
)


class DepthwiseSeparableBlock(nn.Module):
    """Lightweight pointwise + depthwise + pointwise convolution block."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                groups=out_channels,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SCSEModule(nn.Module):
    """Concurrent channel and spatial squeeze-excitation."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)

        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

        self.spatial_attention = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channel_features = x * self.channel_attention(x)
        spatial_features = x * self.spatial_attention(x)
        return channel_features + spatial_features


class BlockDCT(nn.Module):
    """Orthonormal 8x8 block DCT; output: [B, 64, H/8, W/8]."""

    def __init__(self, block_size: int = 8, mean: tuple[float, ...] = MEAN, std: tuple[float, ...] = STD):
        super().__init__()
        self.block_size = block_size
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

        n = block_size
        basis = torch.empty(n, n, dtype=torch.float32)
        for u in range(n):
            alpha = (1.0 / n) ** 0.5 if u == 0 else (2.0 / n) ** 0.5
            for pos in range(n):
                basis[u, pos] = alpha * torch.cos(
                    torch.tensor((2 * pos + 1) * u * torch.pi / (2 * n))
                )
        self.register_buffer("basis", basis)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=image.device.type, enabled=False):
            image = image.float() * self.std + self.mean
            image = image.clamp(0.0, 1.0)

            gray = (
                0.299 * image[:, 0:1]
                + 0.587 * image[:, 1:2]
                + 0.114 * image[:, 2:3]
            )

            batch_size, _, height, width = gray.shape
            n = self.block_size
            pad_h = (n - height % n) % n
            pad_w = (n - width % n) % n

            if pad_h or pad_w:
                gray = F.pad(gray, (0, pad_w, 0, pad_h), mode="replicate")

            patches = F.unfold(gray, kernel_size=n, stride=n)
            grid_h = gray.shape[-2] // n
            grid_w = gray.shape[-1] // n
            patches = patches.transpose(1, 2).reshape(
                batch_size, grid_h * grid_w, n, n
            )

            basis = self.basis.to(device=image.device, dtype=torch.float32)
            coeff = torch.matmul(basis, patches)
            coeff = torch.matmul(coeff, basis.t())

            coeff = coeff.reshape(batch_size, grid_h, grid_w, n, n)
            coeff = coeff.permute(0, 3, 4, 1, 2).contiguous()
            coeff = coeff.reshape(batch_size, n * n, grid_h, grid_w)

            coeff = torch.sign(coeff) * torch.log1p(torch.abs(coeff) * 8.0)

        return coeff


class LightweightFrequencyHead(nn.Module):
    """Small DCT feature encoder."""

    def __init__(self, out_channels: int = 32):
        super().__init__()
        self.block_dct = BlockDCT(block_size=8)

        self.projection = nn.Sequential(
            nn.Conv2d(64, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.refine = DepthwiseSeparableBlock(out_channels, out_channels)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        dct_map = self.block_dct(image)
        features = self.projection(dct_map)
        return self.refine(features)


class LiteMID(nn.Module):
    """Lightweight Multi-view Iterative Decoder."""

    def __init__(self, in_channels: tuple[int, ...] = (24, 40, 112, 1280), width: int = 48):
        super().__init__()

        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(ch, width, kernel_size=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(inplace=True),
                )
                for ch in in_channels
            ]
        )

        self.x00 = DepthwiseSeparableBlock(width * 2, width)
        self.x11 = DepthwiseSeparableBlock(width * 2, width)
        self.x22 = DepthwiseSeparableBlock(width * 2, width)

        self.x01 = DepthwiseSeparableBlock(width * 3, width)
        self.x12 = DepthwiseSeparableBlock(width * 3, width)

        self.x02 = DepthwiseSeparableBlock(width * 4, width)

        self.refine = SCSEModule(width)

    @staticmethod
    def upsample_to(x: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            x,
            size=reference.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    def forward(
        self, f0: torch.Tensor, f1: torch.Tensor, f2: torch.Tensor, f3: torch.Tensor
    ) -> torch.Tensor:
        p0, p1, p2, p3 = [
            projection(feature)
            for projection, feature in zip(self.projections, (f0, f1, f2, f3))
        ]

        x00 = self.x00(torch.cat([self.upsample_to(p3, p2), p2], dim=1))
        x11 = self.x11(torch.cat([self.upsample_to(p2, p1), p1], dim=1))
        x22 = self.x22(torch.cat([self.upsample_to(p1, p0), p0], dim=1))

        x01 = self.x01(torch.cat([self.upsample_to(x00, x11), x11, p1], dim=1))
        x12 = self.x12(torch.cat([self.upsample_to(x11, x22), x22, p0], dim=1))

        x02 = self.x02(torch.cat([self.upsample_to(x01, x22), x12, x22, p0], dim=1))

        return self.refine(x02)


class LightweightDTD(nn.Module):
    """Multi-task tampered text segmentation + multi-label artifact classification model."""

    def __init__(
        self,
        pretrained: bool = False,
        out_channels: int = 1,
        num_classes: int = NUM_CLASSES,
        frequency_channels: int = 32,
        decoder_width: int = 48,
    ):
        super().__init__()
        self.num_classes = num_classes

        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b0(weights=weights)
        self.encoder = backbone.features

        self.frequency_branch = LightweightFrequencyHead(out_channels=frequency_channels)

        self.frequency_fusion = nn.Sequential(
            SCSEModule(40 + frequency_channels),
            nn.Conv2d(40 + frequency_channels, 40, kernel_size=1, bias=False),
            nn.BatchNorm2d(40),
            nn.ReLU(inplace=True),
        )

        self.decoder = LiteMID(in_channels=(24, 40, 112, 1280), width=decoder_width)
        self.segmentation_head = nn.Conv2d(decoder_width, out_channels, kernel_size=1)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.classification_head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.2),
            nn.Linear(decoder_width * 2, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        input_size = x.shape[-2:]
        f0 = f1 = f2 = f3 = None

        z = x
        for idx, stage in enumerate(self.encoder):
            z = stage(z)
            if idx == 2:
                f0 = z
            elif idx == 3:
                f1 = z
            elif idx == 5:
                f2 = z
            elif idx == 8:
                f3 = z

        freq = self.frequency_branch(x)
        if freq.shape[-2:] != f1.shape[-2:]:
            freq = F.interpolate(
                freq,
                size=f1.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        f1 = self.frequency_fusion(torch.cat([f1, freq], dim=1))
        decoded = self.decoder(f0, f1, f2, f3)

        pooled_feat = torch.cat([self.avg_pool(decoded), self.max_pool(decoded)], dim=1)
        class_logits = self.classification_head(pooled_feat)

        mask_logits = self.segmentation_head(decoded)
        mask_logits = F.interpolate(
            mask_logits,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )

        return mask_logits, class_logits


@dataclass
class PredictionVisuals:
    """Rendered visualization images and structured inference metrics."""

    original_size: tuple[int, int]
    processed_size: tuple[int, int]
    prob_map: np.ndarray
    binary_mask: np.ndarray
    tampered_pixels: int
    total_pixels: int
    tampered_area_pct: float
    all_class_probs: dict[str, float]
    top3_classes: list[tuple[str, float]]
    active_classes: list[tuple[str, float]]
    resized_image: Image.Image
    overlay_image: Image.Image
    heatmap_image: Image.Image
    mask_image: Image.Image


def render_heatmap(prob_map: np.ndarray) -> Image.Image:
    """Map a [0, 1] probability map to an inferno-style RGB PIL image."""
    clipped = np.clip(prob_map, 0.0, 1.0)
    scaled = clipped * (len(_INFERNO_STOPS) - 1)
    idx_low = np.floor(scaled).astype(np.int32)
    idx_high = np.minimum(idx_low + 1, len(_INFERNO_STOPS) - 1)
    frac = (scaled - idx_low)[..., None]

    rgb = (1.0 - frac) * _INFERNO_STOPS[idx_low] + frac * _INFERNO_STOPS[idx_high]
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def render_overlay(resized_image: Image.Image, binary_mask: np.ndarray, alpha: float = 0.42) -> Image.Image:
    """Blend a translucent red highlight onto tampered pixels of the resized image."""
    base = np.asarray(resized_image.convert("RGB"), dtype=np.float32)
    overlay = base.copy()
    mask_bool = binary_mask.astype(bool)
    tint = np.array([239.0, 56.0, 56.0], dtype=np.float32)
    overlay[mask_bool] = (1.0 - alpha) * base[mask_bool] + alpha * tint
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB")


def pil_to_data_uri(image: Image.Image) -> str:
    """Encode a PIL image as a base64 PNG data URI."""
    buf = BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class TamperDetector:
    """Thread-safe inference wrapper around LightweightDTD and its checkpoint."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
        device: str | None = None,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = LightweightDTD(
            pretrained=False,
            out_channels=1,
            num_classes=NUM_CLASSES,
            frequency_channels=32,
            decoder_width=48,
        ).to(self.device)

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )
        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else checkpoint
        )
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

        self.checkpoint_meta: dict[str, Any] = {}
        if isinstance(checkpoint, dict):
            for key in ("epoch", "best_val_dice", "val_macro_f1", "val_micro_f1", "val_mAP", "val_exact_match"):
                if key in checkpoint:
                    val = checkpoint[key]
                    self.checkpoint_meta[key] = float(val) if isinstance(val, (float, np.floating)) else int(val)

        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ]
        )

    def preprocess(self, image: Image.Image) -> tuple[Image.Image, tuple[int, int]]:
        """Normalize orientation, convert to RGB, and resize to 588x588."""
        transposed = ImageOps.exif_transpose(image).convert("RGB")
        original_size = transposed.size
        resized = transposed.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        return resized, original_size

    @torch.no_grad()
    def predict(self, image: Image.Image, threshold: float = 0.5, top_k: int = 3) -> PredictionVisuals:
        """Run segmentation + multi-label classification on a single PIL image."""
        if not (0.0 < threshold < 1.0):
            raise ValueError("threshold must be strictly between 0 and 1")

        resized_image, original_size = self.preprocess(image)
        tensor = self.transform(resized_image).unsqueeze(0).to(self.device)

        mask_logits, class_logits = self.model(tensor)
        prob_map = torch.sigmoid(mask_logits.float())[0, 0].cpu().numpy()
        binary_mask = (prob_map >= threshold).astype(np.uint8)

        class_probs = torch.sigmoid(class_logits.float())[0].cpu().numpy()
        all_class_probs = {
            CLASS_NAMES[i]: float(class_probs[i])
            for i in range(NUM_CLASSES)
        }
        sorted_classes = sorted(
            all_class_probs.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        top3_classes = sorted_classes[: min(top_k, NUM_CLASSES)]
        active_classes = [
            (name, score)
            for name, score in sorted_classes
            if score >= threshold
        ]

        tampered_pixels = int(binary_mask.sum())
        total_pixels = int(binary_mask.size)
        tampered_area_pct = (tampered_pixels / total_pixels) * 100.0 if total_pixels else 0.0

        overlay_image = render_overlay(resized_image, binary_mask)
        heatmap_image = render_heatmap(prob_map)
        mask_image = Image.fromarray((binary_mask * 255).astype(np.uint8), mode="L")

        return PredictionVisuals(
            original_size=original_size,
            processed_size=IMAGE_SIZE,
            prob_map=prob_map,
            binary_mask=binary_mask,
            tampered_pixels=tampered_pixels,
            total_pixels=total_pixels,
            tampered_area_pct=tampered_area_pct,
            all_class_probs=all_class_probs,
            top3_classes=top3_classes,
            active_classes=active_classes,
            resized_image=resized_image,
            overlay_image=overlay_image,
            heatmap_image=heatmap_image,
            mask_image=mask_image,
        )
