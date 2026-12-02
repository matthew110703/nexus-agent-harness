"""HunyuanVideo-1.5 (8.3B) GPU worker backend.

Runs inside the isolated Python 3.12 venv (transformers==4.57.1, diffusers==0.35.0,
numpy==1.26.4). Assembles the symlinked `ckpts/` tree on local SSD without duplicating
Drive weights, reuses `models/_bf16_cache/` (stream-converting 31 GB FP32 transformers
to BF16 once when needed), supports all 11 variants, ByT5 quoted-text glyphs, SigLIP I2V,
deferred latent 720p/1080p SR, and an automatic OOM memory-profile ladder (A -> B -> C -> D).
"""

from __future__ import annotations

import gc
import os
import shutil
from pathlib import Path
from typing import Any, Callable, Optional

ProgressFn = Callable[[str, str, Optional[int], Optional[int]], None]

OOM_LADDER = ("A", "B", "C", "D")


def _ensure_symlink(link_path: Path, target_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.exists():
        if link_path.is_symlink() and link_path.resolve() == target_path.resolve():
            return
        if link_path.is_dir() and not link_path.is_symlink():
            shutil.rmtree(link_path)
        else:
            link_path.unlink(missing_ok=True)
    os.symlink(target_path, link_path, target_is_directory=target_path.is_dir())


def _resolve_dir(stage_root: Path, models_root: Path, name: str) -> Path:
    staged = stage_root / name
    if staged.is_dir():
        return staged
    return models_root / name


def _maybe_get_bf16_transformer(
    models_root: Path,
    stage_root: Path,
    variant_id: str,
    emit_progress: ProgressFn,
) -> Path:
    """Return a BF16-converted transformer directory (reusing Drive `_bf16_cache/` if present)."""
    cache_name = f"hunyuan__transformer__{variant_id}"
    for base in (stage_root / "_bf16_cache", models_root / "_bf16_cache"):
        cand = base / cache_name
        if (cand / "diffusion_pytorch_model.safetensors").is_file() and (cand / "config.json").is_file():
            return cand

    src_dir = _resolve_dir(stage_root, models_root, "HunyuanVideo-1.5") / "transformer" / variant_id
    src_weights = src_dir / "diffusion_pytorch_model.safetensors"
    if not src_weights.is_file():
        raise FileNotFoundError(f"Missing HunyuanVideo-1.5 transformer weights: {src_weights}")

    # Convert FP32 -> BF16 once into local stage _bf16_cache to cut RAM/VRAM footprint in half (~16.6 GB)
    dest_dir = stage_root / "_bf16_cache" / cache_name
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_weights = dest_dir / "diffusion_pytorch_model.safetensors"
    dest_cfg = dest_dir / "config.json"

    emit_progress(
        "loading_model",
        f"Converting HunyuanVideo-1.5 {variant_id} to BF16 cache (one-time)...",
        None,
        None,
    )
    import torch
    from safetensors import safe_open  # type: ignore[import-not-found]
    from safetensors.torch import save_file  # type: ignore[import-not-found]

    tensors: dict[str, Any] = {}
    with safe_open(str(src_weights), framework="pt", device="cpu") as f:
        for key in f.keys():
            t = f.get_tensor(key)
            tensors[key] = t.to(torch.bfloat16) if t.dtype == torch.float32 else t
    tmp_path = dest_weights.with_suffix(".safetensors.tmp")
    save_file(tensors, str(tmp_path))
    os.replace(tmp_path, dest_weights)
    del tensors
    gc.collect()
    if (src_dir / "config.json").is_file():
        shutil.copy2(src_dir / "config.json", dest_cfg)
    return dest_dir


def assemble_hunyuan_ckpts(
    models_root: Path,
    stage_root: Path,
    variant_id: str,
    emit_progress: ProgressFn,
    *,
    sr_variant: Optional[str] = None,
) -> Path:
    """Assemble symlinked HunyuanVideo-1.5 ckpts/ directory on local SSD."""
    hy_root = _resolve_dir(stage_root, models_root, "HunyuanVideo-1.5")
    ckpts = stage_root / "hunyuan15_ckpts"
    ckpts.mkdir(parents=True, exist_ok=True)

    # Core transformer (BF16 cached)
    bf16_tx = _maybe_get_bf16_transformer(models_root, stage_root, variant_id, emit_progress)
    _ensure_symlink(ckpts / "transformer" / variant_id, bf16_tx)

    # Optional SR transformer + upsampler
    if sr_variant:
        bf16_sr = _maybe_get_bf16_transformer(models_root, stage_root, sr_variant, emit_progress)
        _ensure_symlink(ckpts / "transformer" / sr_variant, bf16_sr)
        if (hy_root / "upsampler" / sr_variant).is_dir():
            _ensure_symlink(ckpts / "upsampler" / sr_variant, hy_root / "upsampler" / sr_variant)

    # VAE (prefer _bf16_cache/hunyuan__vae if present)
    vae_src = hy_root / "vae"
    for base in (stage_root / "_bf16_cache", models_root / "_bf16_cache"):
        cand = base / "hunyuan__vae"
        if (cand / "diffusion_pytorch_model.safetensors").is_file():
            vae_src = cand
            break
    _ensure_symlink(ckpts / "vae", vae_src)
    _ensure_symlink(ckpts / "scheduler", hy_root / "scheduler")

    # Text & vision encoders
    qwen_dir = _resolve_dir(stage_root, models_root, "Qwen2.5-VL-7B-Instruct")
    byt5_dir = _resolve_dir(stage_root, models_root, "byt5-small")
    glyph_dir = _resolve_dir(stage_root, models_root, "Glyph-SDXL-v2")
    redux_dir = _resolve_dir(stage_root, models_root, "FLUX.1-Redux-dev")

    _ensure_symlink(ckpts / "text_encoder" / "llm", qwen_dir)
    _ensure_symlink(ckpts / "text_encoder" / "byt5-small", byt5_dir)
    _ensure_symlink(ckpts / "text_encoder" / "Glyph-SDXL-v2", glyph_dir)
    if (redux_dir / "image_encoder").is_dir():
        _ensure_symlink(ckpts / "vision_encoder" / "siglip", redux_dir)

    return ckpts


class Hunyuan15Backend:
    """Isolated GPU backend for Tencent HunyuanVideo-1.5 (8.3B)."""

    def __init__(self) -> None:
        self._pipe: Any = None
        self._loaded_variant: Optional[str] = None
        self._loaded_profile: Optional[str] = None

    def _release_cuda(self) -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    def _apply_memory_profile(self, pipe: Any, profile: str) -> None:
        if hasattr(pipe, "vae"):
            if hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            if hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()

        if profile == "A":
            pipe.to("cuda")
        elif profile == "B" and hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()
        elif profile == "C" and hasattr(pipe, "enable_group_offload"):
            pipe.enable_group_offload(onload_device="cuda", offload_device="cpu", offload_type="leaf_level", use_stream=True)
        elif hasattr(pipe, "enable_sequential_cpu_offload"):
            pipe.enable_sequential_cpu_offload()
        elif hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()

    def _default_profile(self, requested: str) -> str:
        if requested in OOM_LADDER:
            return requested
        import torch

        vram_gib = (
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if torch.cuda.is_available()
            else 0.0
        )
        if vram_gib >= 70.0:
            return "A"
        if vram_gib >= 35.0:
            return "B"
        return "D"

    def generate(self, payload: dict[str, Any], emit_progress: ProgressFn) -> dict[str, Any]:
        import torch
        from PIL import Image
        from diffusers.utils import export_to_video  # type: ignore[import-not-found]

        models_root = Path(str(payload["models_root"]))
        stage_root = Path(str(payload["stage_root"]))
        mode = str(payload.get("mode") or "t2v")
        variant_id = str(payload.get("variant_id") or ("480p_i2v_step_distilled" if mode == "i2v" else "480p_t2v_distilled"))
        enable_sr = bool(payload.get("enable_sr", False))
        sr_target = str(payload.get("sr_target") or "720p")
        sr_variant = f"{sr_target}_sr_distilled" if enable_sr else None

        ckpts = assemble_hunyuan_ckpts(
            models_root,
            stage_root,
            variant_id,
            emit_progress,
            sr_variant=sr_variant,
        )

        prompt = str(payload["prompt"])
        negative_prompt = str(payload.get("negative_prompt") or "")
        width = int(payload.get("width") or (1280 if variant_id.startswith("720p") else 848))
        height = int(payload.get("height") or (720 if variant_id.startswith("720p") else 480))
        fps = int(payload.get("fps") or 24)
        num_frames = int(payload.get("num_frames") or 121)
        steps = int(payload.get("steps") or 12)
        guidance = float(payload.get("guidance_scale") or 6.0)
        seed = int(payload.get("seed") or 42)
        out_path = Path(str(payload["output_path"]))
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Ensure dimensions are multiples of 16 and frames 4k+1
        width = max(256, (width // 16) * 16)
        height = max(256, (height // 16) * 16)
        num_frames = max(9, ((num_frames - 1) // 4) * 4 + 1)

        start_profile = self._default_profile(str(payload.get("memory_profile") or "auto"))
        ladder_start = OOM_LADDER.index(start_profile)

        last_oom: Optional[Exception] = None
        for profile in OOM_LADDER[ladder_start:]:
            try:
                frames = self._run_with_profile(
                    ckpts=ckpts,
                    variant_id=variant_id,
                    sr_variant=sr_variant,
                    mode=mode,
                    profile=profile,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    start_image_path=payload.get("start_image_path"),
                    width=width,
                    height=height,
                    num_frames=num_frames,
                    steps=steps,
                    guidance=guidance,
                    seed=seed,
                    emit_progress=emit_progress,
                )
                emit_progress("post_processing", "Encoding MP4 container...", None, None)
                export_to_video(frames, str(out_path), fps=fps)
                self._release_cuda()
                final_w = 1920 if sr_variant == "1080p_sr_distilled" else (1280 if sr_variant == "720p_sr_distilled" else width)
                final_h = 1080 if sr_variant == "1080p_sr_distilled" else (720 if sr_variant == "720p_sr_distilled" else height)
                return {
                    "output_path": str(out_path),
                    "width": final_w,
                    "height": final_h,
                    "fps": fps,
                    "duration_s": round(num_frames / max(fps, 1), 2),
                    "has_audio": False,
                }
            except torch.cuda.OutOfMemoryError as oom:
                last_oom = oom
                self._pipe = None
                self._loaded_variant = None
                self._release_cuda()
                emit_progress(
                    "loading_model",
                    f"CUDA OOM under profile {profile}; stepping down memory profile...",
                    None,
                    None,
                )
                continue

        raise RuntimeError(f"HunyuanVideo-1.5 exhausted all memory profiles (A->D): {last_oom}")

    def _run_with_profile(
        self,
        *,
        ckpts: Path,
        variant_id: str,
        sr_variant: Optional[str],
        mode: str,
        profile: str,
        prompt: str,
        negative_prompt: str,
        start_image_path: Optional[str],
        width: int,
        height: int,
        num_frames: int,
        steps: int,
        guidance: float,
        seed: int,
        emit_progress: ProgressFn,
    ) -> Any:
        import torch
        from PIL import Image

        if self._pipe is None or self._loaded_variant != variant_id or self._loaded_profile != profile:
            self._pipe = None
            self._release_cuda()
            emit_progress(
                "loading_model",
                f"Loading HunyuanVideo-1.5 ({variant_id}, profile {profile})...",
                None,
                None,
            )
            if mode == "i2v":
                from diffusers import HunyuanVideo15ImageToVideoPipeline as PipeCls  # type: ignore[import-not-found]
            else:
                from diffusers import HunyuanVideo15Pipeline as PipeCls  # type: ignore[import-not-found]

            pipe = PipeCls.from_pretrained(
                str(ckpts),
                transformer_subfolder=f"transformer/{variant_id}",
                torch_dtype=torch.bfloat16,
            )
            self._apply_memory_profile(pipe, profile)
            self._pipe = pipe
            self._loaded_variant = variant_id
            self._loaded_profile = profile

        def _cb(_pipe: Any, step: int, _t: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
            emit_progress("generating", f"Denoising step {step + 1} / {steps}", step + 1, steps)
            return cb_kwargs

        generator = torch.Generator(device="cpu").manual_seed(seed)
        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative_prompt or None,
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "num_inference_steps": steps,
            "guidance_scale": guidance,
            "generator": generator,
            "callback_on_step_end": _cb,
        }
        if mode == "i2v" and start_image_path:
            call_kwargs["image"] = Image.open(start_image_path).convert("RGB")

        if sr_variant:
            call_kwargs["output_type"] = "latent"
            latents = self._pipe(**call_kwargs).frames
            emit_progress("upscaling", f"Running HunyuanVideo-1.5 latent SR ({sr_variant})...", None, None)
            from diffusers import HunyuanVideo15SuperResolutionPipeline  # type: ignore[import-not-found]

            sr_pipe = HunyuanVideo15SuperResolutionPipeline.from_pretrained(
                str(ckpts),
                transformer_subfolder=f"transformer/{sr_variant}",
                upsampler_subfolder=f"upsampler/{sr_variant}",
                torch_dtype=torch.bfloat16,
            )
            self._apply_memory_profile(sr_pipe, profile)
            sr_out = sr_pipe(
                prompt=prompt,
                latents=latents,
                num_inference_steps=8,
                generator=torch.Generator(device="cpu").manual_seed(seed),
            ).frames[0]
            del sr_pipe
            self._release_cuda()
            return sr_out

        return self._pipe(**call_kwargs).frames[0]
