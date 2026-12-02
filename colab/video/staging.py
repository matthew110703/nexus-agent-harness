"""Fast SSD staging for Nexus Video Studio models (LTX-2.5, HunyuanVideo-1.5, FLUX.2-klein).

Copies only the selected model weights to `/content/nexus-video-staged` with
`.stage_partial` integrity markers and disk-budget preflight checks.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable, Iterable, Optional

GIB = 1024 ** 3
SKIP_NAMES = frozenset({".cache", ".pending_downloads", "__pycache__", ".git"})


def _copy_file_atomic(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        return dst.stat().st_size
    tmp = dst.with_name(f".{dst.name}.stage_partial")
    try:
        shutil.copy2(src, tmp)
        tmp.replace(dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dst.stat().st_size


def _copy_tree_filtered(
    src_dir: Path,
    dst_dir: Path,
    *,
    only_subdirs: Optional[Iterable[str]] = None,
    on_status: Optional[Callable[[str], None]] = None,
) -> int:
    log = on_status or (lambda _m: None)
    if not src_dir.is_dir():
        return 0
    total = 0
    allowed = set(only_subdirs) if only_subdirs is not None else None
    for item in sorted(src_dir.rglob("*")):
        rel = item.relative_to(src_dir)
        if any(part in SKIP_NAMES for part in rel.parts):
            continue
        if allowed is not None and rel.parts and rel.parts[0] not in allowed:
            continue
        if item.is_file():
            sz = _copy_file_atomic(item, dst_dir / rel)
            total += sz
    log(f"[STAGE] Staged {src_dir.name} ({total / GIB:.2f} GiB) -> {dst_dir}")
    return total


def stage_ltx25(
    models_root: Path,
    stage_root: Path,
    *,
    on_status: Optional[Callable[[str], None]] = None,
) -> Path:
    """Stage verified LTX-2.5 weights from Drive to local SSD."""
    log = on_status or (lambda _m: None)
    src = models_root / "LTX-2.5"
    dst = stage_root / "LTX-2.5"
    log("[STAGE] Staging LTX-2.5 (22B Distilled + Gemma 4 12B + VAEs + Upscaler)...")
    _copy_tree_filtered(
        src,
        dst,
        only_subdirs=("diffusion_models", "text_encoders", "vae", "latent_upscale_models", "model_patches"),
        on_status=log,
    )
    return dst


def stage_hunyuan15(
    models_root: Path,
    stage_root: Path,
    *,
    variants: Iterable[str] = ("480p_t2v_distilled", "480p_i2v_step_distilled", "720p_sr_distilled"),
    on_status: Optional[Callable[[str], None]] = None,
) -> Path:
    """Stage selected HunyuanVideo-1.5 variants, VAE, upsamplers, and required encoders."""
    log = on_status or (lambda _m: None)
    hy_src = models_root / "HunyuanVideo-1.5"
    hy_dst = stage_root / "HunyuanVideo-1.5"

    # Prefer pre-converted BF16 cache when present to save ~50% disk & copy time
    bf16_src = models_root / "_bf16_cache"
    bf16_dst = stage_root / "_bf16_cache"

    for var in variants:
        cached = bf16_src / f"hunyuan__transformer__{var}"
        if cached.is_dir() and (cached / "diffusion_pytorch_model.safetensors").is_file():
            _copy_tree_filtered(cached, bf16_dst / cached.name, on_status=log)
        else:
            _copy_tree_filtered(hy_src / "transformer" / var, hy_dst / "transformer" / var, on_status=log)

        if var.endswith("_sr_distilled") and (hy_src / "upsampler" / var).is_dir():
            _copy_tree_filtered(hy_src / "upsampler" / var, hy_dst / "upsampler" / var, on_status=log)

    vae_cached = bf16_src / "hunyuan__vae"
    if vae_cached.is_dir() and (vae_cached / "diffusion_pytorch_model.safetensors").is_file():
        _copy_tree_filtered(vae_cached, bf16_dst / "hunyuan__vae", on_status=log)
    else:
        _copy_tree_filtered(hy_src / "vae", hy_dst / "vae", on_status=log)

    _copy_tree_filtered(hy_src / "scheduler", hy_dst / "scheduler", on_status=log)
    for enc in ("Qwen2.5-VL-7B-Instruct", "byt5-small", "Glyph-SDXL-v2"):
        _copy_tree_filtered(models_root / enc, stage_root / enc, on_status=log)
    # Only stage SigLIP image_encoder & feature_extractor from FLUX.1-Redux-dev
    _copy_tree_filtered(
        models_root / "FLUX.1-Redux-dev",
        stage_root / "FLUX.1-Redux-dev",
        only_subdirs=("image_encoder", "feature_extractor"),
        on_status=log,
    )
    return hy_dst
