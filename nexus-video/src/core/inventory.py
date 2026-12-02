"""Google Drive model inventory & structural integrity checks for Nexus Video Studio.

Scoped strictly to LTX-2.5, HunyuanVideo-1.5 (+ its required encoders), and optional
FLUX.2-klein-4B keyframes. Wan models are intentionally excluded.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

GIB = 1024 ** 3

LTX25_REQUIRED_FILES: dict[str, tuple[str, int]] = {
    "transformer": ("diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors", 1 * GIB),
    "text_encoder": ("text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", 1 * GIB),
    "video_vae": ("vae/ltx-2.5-video-vae-bf16.safetensors", 100 * 1024 * 1024),
    "audio_vae": ("vae/ltx-2.5-audio-vae-bf16.safetensors", 50 * 1024 * 1024),
}

LTX25_OPTIONAL_FILES: dict[str, str] = {
    "spatial_upscaler": "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
    "duration_head": "model_patches/ltx-2.5-duration-head-bf16.safetensors",
}

HUNYUAN_TRANSFORMER_VARIANTS: tuple[str, ...] = (
    "480p_t2v",
    "480p_t2v_distilled",
    "480p_i2v",
    "480p_i2v_distilled",
    "480p_i2v_step_distilled",
    "720p_t2v",
    "720p_i2v",
    "720p_i2v_distilled",
    "720p_i2v_distilled_sparse",
    "720p_sr_distilled",
    "1080p_sr_distilled",
)


@dataclass
class LTX25Inspection:
    root: Path
    status: str  # ready | incomplete | unavailable
    size_bytes: int = 0
    missing_files: list[str] = field(default_factory=list)
    has_spatial_upscaler: bool = False
    has_duration_head: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass
class Hunyuan15Inspection:
    root: Path
    status: str  # ready | incomplete | unavailable
    size_bytes: int = 0
    available_variants: list[str] = field(default_factory=list)
    missing_variants: list[str] = field(default_factory=list)
    missing_files: list[str] = field(default_factory=list)
    has_720p_sr: bool = False
    has_1080p_sr: bool = False
    has_i2v_vision_encoder: bool = False
    has_bf16_cache: bool = False
    bf16_cached_entries: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class FluxKeyframeInspection:
    root: Path
    available: bool
    size_bytes: int = 0
    reason: str = ""


@dataclass
class VideoDriveInventory:
    models_root: Path
    ltx25: LTX25Inspection
    hunyuan15: Hunyuan15Inspection
    flux_keyframe: FluxKeyframeInspection


def _safe_file_size(path: Path) -> int:
    try:
        return path.stat().st_size if path.is_file() else 0
    except OSError:
        return 0


def _read_json(path: Path) -> Optional[dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _verify_hf_sharded_dir(model_dir: Path) -> tuple[bool, int, list[str]]:
    """Verify a Hugging Face safetensors/bin directory (sharded or single-file)."""
    if not model_dir.is_dir():
        return False, 0, [f"Missing directory {model_dir.name}/"]

    total_bytes = 0
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        idx_path = model_dir / index_name
        if idx_path.is_file():
            data = _read_json(idx_path)
            weight_map = data.get("weight_map") if isinstance(data, dict) else None
            if not isinstance(weight_map, dict) or not weight_map:
                return False, 0, [f"Malformed index {model_dir.name}/{index_name}"]
            shards = sorted({str(v) for v in weight_map.values()})
            missing: list[str] = []
            for shard in shards:
                sp = model_dir / shard
                sz = _safe_file_size(sp)
                if sz <= 0:
                    missing.append(f"{model_dir.name}/{shard}")
                else:
                    total_bytes += sz
            if missing:
                return False, total_bytes, missing
            return True, total_bytes, []

    for candidate in ("model.safetensors", "pytorch_model.bin", "diffusion_pytorch_model.safetensors"):
        sz = _safe_file_size(model_dir / candidate)
        if sz > 0:
            return True, sz, []

    return False, 0, [f"No weights found in {model_dir.name}/"]


def inspect_ltx25(models_root: Path, *, min_file_bytes: bool = True) -> LTX25Inspection:
    """Verify LTX-2.5 safetensors components on Drive or local staging."""
    root = models_root / "LTX-2.5"
    if not root.is_dir():
        return LTX25Inspection(
            root=root,
            status="unavailable",
            missing_files=["LTX-2.5/ folder not found"],
            notes=["Place LTX-2.5 weights under MyDrive/Nexus/models/LTX-2.5/."],
        )

    missing: list[str] = []
    total_bytes = 0
    for _key, (rel_path, expected_min) in LTX25_REQUIRED_FILES.items():
        fp = root / rel_path
        sz = _safe_file_size(fp)
        threshold = expected_min if min_file_bytes else 1
        if sz < threshold:
            missing.append(rel_path)
        else:
            total_bytes += sz

    has_upscaler = False
    upscaler_sz = _safe_file_size(root / LTX25_OPTIONAL_FILES["spatial_upscaler"])
    if upscaler_sz > 0:
        has_upscaler = True
        total_bytes += upscaler_sz

    has_duration = False
    duration_sz = _safe_file_size(root / LTX25_OPTIONAL_FILES["duration_head"])
    if duration_sz > 0:
        has_duration = True
        total_bytes += duration_sz

    notes: list[str] = []
    if has_upscaler:
        notes.append("2x latent spatial upscaler verified.")
    if has_duration:
        notes.append("Duration head patch verified.")
    if not missing:
        notes.append("Supports synchronized audio + video, T2V, I2V, and FLF2V.")

    return LTX25Inspection(
        root=root,
        status="ready" if not missing else "incomplete",
        size_bytes=total_bytes,
        missing_files=missing,
        has_spatial_upscaler=has_upscaler,
        has_duration_head=has_duration,
        notes=notes,
    )


def inspect_hunyuan15(models_root: Path, *, min_file_bytes: bool = True) -> Hunyuan15Inspection:
    """Verify HunyuanVideo-1.5 transformers, VAE, upsamplers, and required encoders."""
    root = models_root / "HunyuanVideo-1.5"
    if not root.is_dir():
        return Hunyuan15Inspection(
            root=root,
            status="unavailable",
            missing_files=["HunyuanVideo-1.5/ folder not found"],
            notes=["Place HunyuanVideo-1.5 weights under MyDrive/Nexus/models/HunyuanVideo-1.5/."],
        )

    missing_files: list[str] = []
    available_variants: list[str] = []
    missing_variants: list[str] = []
    total_bytes = 0
    weight_min = 100 * 1024 * 1024 if min_file_bytes else 1

    # 1. Core VAE & scheduler
    vae_path = root / "vae" / "diffusion_pytorch_model.safetensors"
    vae_sz = _safe_file_size(vae_path)
    if vae_sz < weight_min:
        missing_files.append("HunyuanVideo-1.5/vae/diffusion_pytorch_model.safetensors")
    else:
        total_bytes += vae_sz

    if not (root / "scheduler" / "scheduler_config.json").is_file():
        missing_files.append("HunyuanVideo-1.5/scheduler/scheduler_config.json")

    # 2. Transformer variants
    for variant in HUNYUAN_TRANSFORMER_VARIANTS:
        wpath = root / "transformer" / variant / "diffusion_pytorch_model.safetensors"
        sz = _safe_file_size(wpath)
        if sz >= weight_min:
            available_variants.append(variant)
            total_bytes += sz
        else:
            missing_variants.append(variant)

    base_variants = [v for v in available_variants if not v.endswith("_sr_distilled")]
    if not base_variants:
        missing_files.append("At least one base transformer variant (e.g. 480p_t2v_distilled or 480p_i2v_step_distilled)")

    # 3. Upsamplers for latent SR
    up720 = _safe_file_size(root / "upsampler" / "720p_sr_distilled" / "diffusion_pytorch_model.safetensors")
    up1080 = _safe_file_size(root / "upsampler" / "1080p_sr_distilled" / "diffusion_pytorch_model.safetensors")
    has_720p_sr = "720p_sr_distilled" in available_variants and up720 > 0
    has_1080p_sr = "1080p_sr_distilled" in available_variants and up1080 > 0
    total_bytes += up720 + up1080

    # 4. Required encoders in sibling folders under models_root
    qwen_ok, qwen_bytes, qwen_missing = _verify_hf_sharded_dir(models_root / "Qwen2.5-VL-7B-Instruct")
    if qwen_ok:
        total_bytes += qwen_bytes
    else:
        missing_files.extend(qwen_missing)

    byt5_ok, byt5_bytes, byt5_missing = _verify_hf_sharded_dir(models_root / "byt5-small")
    if byt5_ok:
        total_bytes += byt5_bytes
    else:
        missing_files.extend(byt5_missing)

    glyph_dir = models_root / "Glyph-SDXL-v2"
    if not glyph_dir.is_dir():
        missing_files.append("Glyph-SDXL-v2/ directory")

    redux_dir = models_root / "FLUX.1-Redux-dev"
    has_i2v_vision = (redux_dir / "image_encoder").is_dir() and (redux_dir / "feature_extractor").is_dir()

    # 5. BF16 cache check
    bf16_root = models_root / "_bf16_cache"
    cached_entries: list[str] = []
    if bf16_root.is_dir():
        cached_entries = sorted(
            p.name for p in bf16_root.iterdir() if p.is_dir() and p.name.startswith("hunyuan__")
        )

    notes: list[str] = [
        f"{len(base_variants)} base generation variant(s) verified.",
    ]
    if has_720p_sr or has_1080p_sr:
        sr_list = [s for s, ok in (("720p", has_720p_sr), ("1080p", has_1080p_sr)) if ok]
        notes.append(f"Latent super-resolution available: {', '.join(sr_list)}.")
    if has_i2v_vision:
        notes.append("SigLIP vision encoder (FLUX.1-Redux-dev) verified for I2V.")
    else:
        notes.append("SigLIP vision encoder (FLUX.1-Redux-dev) not found; I2V disabled.")
    if cached_entries:
        notes.append(f"Pre-converted BF16 cache entries found: {len(cached_entries)}.")

    status = "ready" if not missing_files else "incomplete"
    return Hunyuan15Inspection(
        root=root,
        status=status,
        size_bytes=total_bytes,
        available_variants=available_variants,
        missing_variants=missing_variants,
        missing_files=missing_files,
        has_720p_sr=has_720p_sr,
        has_1080p_sr=has_1080p_sr,
        has_i2v_vision_encoder=has_i2v_vision,
        has_bf16_cache=bool(cached_entries),
        bf16_cached_entries=cached_entries,
        notes=notes,
    )


def inspect_flux_keyframe(models_root: Path) -> FluxKeyframeInspection:
    """Check if FLUX.2-klein-4B is available for storyboard keyframe generation."""
    root = models_root / "FLUX.2-klein-4B"
    if not root.is_dir():
        return FluxKeyframeInspection(root=root, available=False, reason="FLUX.2-klein-4B/ not found")
    model_index = _read_json(root / "model_index.json")
    if model_index is None:
        return FluxKeyframeInspection(root=root, available=False, reason="Missing model_index.json")
    total = 0
    for p in root.rglob("*.safetensors"):
        total += _safe_file_size(p)
    if total <= 0:
        return FluxKeyframeInspection(root=root, available=False, reason="No safetensors weights found")
    return FluxKeyframeInspection(root=root, available=True, size_bytes=total, reason="Verified FLUX.2-klein-4B")


def scan_video_inventory(models_root: Path, *, min_file_bytes: bool = True) -> VideoDriveInventory:
    """Inspect all supported Nexus Video Studio models under models_root."""
    return VideoDriveInventory(
        models_root=models_root,
        ltx25=inspect_ltx25(models_root, min_file_bytes=min_file_bytes),
        hunyuan15=inspect_hunyuan15(models_root, min_file_bytes=min_file_bytes),
        flux_keyframe=inspect_flux_keyframe(models_root),
    )
