"""LTX-2.5 (22B Distilled) GPU worker backend.

Loads the verified modular safetensors weights from local SSD staging (or Drive):
  - diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors
  - text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors
  - vae/ltx-2.5-video-vae-bf16.safetensors
  - vae/ltx-2.5-audio-vae-bf16.safetensors
  - latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors
  - model_patches/ltx-2.5-duration-head-bf16.safetensors

Supports T2V, I2V, FLF2V, synchronized audio-video generation, and 2x latent upscaling
with adaptive memory offloading for Colab L4 (24 GB), A100-40GB, and A100-80GB.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Callable, Optional

ProgressFn = Callable[[str, str, Optional[int], Optional[int]], None]


def _resolve_ltx25_root(models_root: Path, stage_root: Path) -> Path:
    staged = stage_root / "LTX-2.5"
    if (staged / "diffusion_models").is_dir() and any((staged / "diffusion_models").glob("*.safetensors")):
        return staged
    return models_root / "LTX-2.5"


def _select_memory_profile(requested: str, vram_gib: float) -> str:
    if requested in ("A", "B", "C", "D"):
        return requested
    if vram_gib >= 70.0:
        return "B"  # Component offload keeps peak < 48 GiB on A100-80GB
    if vram_gib >= 35.0:
        return "C"  # Group/layer offload on A100-40GB
    return "D"  # Strict sequential offload + FP8/tiling on L4 24GB


class LTX25Backend:
    """Isolated GPU backend for Lightricks LTX-2.5 22B Distilled."""

    def __init__(self) -> None:
        self._loaded_root: Optional[Path] = None
        self._pipeline: Any = None
        self._engine: str = ""

    def _component_paths(self, root: Path) -> dict[str, Path]:
        return {
            "transformer": root / "diffusion_models" / "ltx-2.5-22b-distilled-transformer-bf16.safetensors",
            "text_encoder": root / "text_encoders" / "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
            "video_vae": root / "vae" / "ltx-2.5-video-vae-bf16.safetensors",
            "audio_vae": root / "vae" / "ltx-2.5-audio-vae-bf16.safetensors",
            "spatial_upscaler": root
            / "latent_upscale_models"
            / "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
            "duration_head": root / "model_patches" / "ltx-2.5-duration-head-bf16.safetensors",
        }

    def _release_cuda(self) -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    def _ensure_loaded(
        self,
        root: Path,
        memory_profile: str,
        emit_progress: ProgressFn,
    ) -> None:
        import torch

        paths = self._component_paths(root)
        for key in ("transformer", "text_encoder", "video_vae", "audio_vae"):
            if not paths[key].is_file():
                raise FileNotFoundError(f"Missing LTX-2.5 component '{key}': {paths[key]}")

        if self._pipeline is not None and self._loaded_root == root:
            return

        vram_gib = (
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if torch.cuda.is_available()
            else 0.0
        )
        profile = _select_memory_profile(memory_profile, vram_gib)
        emit_progress(
            "loading_model",
            f"Loading LTX-2.5 22B Distilled (profile {profile}, {vram_gib:.1f} GiB VRAM)...",
            None,
            None,
        )

        # Prefer official Lightricks `ltx_pipelines` when installed in the py312-ltx25 venv
        try:
            from ltx_pipelines.ti2vid_two_stages import TI2VidTwoStagesPipeline  # type: ignore[import-not-found]

            fp8_mode = profile == "D"
            self._pipeline = TI2VidTwoStagesPipeline(
                checkpoint_path=str(paths["transformer"]),
                gemma_root=str(paths["text_encoder"]),
                video_vae_path=str(paths["video_vae"]),
                audio_vae_path=str(paths["audio_vae"]),
                spatial_upsampler_path=str(paths["spatial_upscaler"])
                if paths["spatial_upscaler"].is_file()
                else None,
                duration_head_path=str(paths["duration_head"]) if paths["duration_head"].is_file() else None,
                fp8transformer=fp8_mode,
                device="cuda" if torch.cuda.is_available() else "cpu",
            )
            self._engine = "ltx_pipelines"
            self._loaded_root = root
            return
        except ImportError:
            pass

        # Fallback: Hugging Face diffusers LTX2Pipeline / single-file loader
        try:
            from diffusers import LTX2Pipeline  # type: ignore[import-not-found]

            pipe = LTX2Pipeline.from_single_file(
                str(paths["transformer"]),
                torch_dtype=torch.bfloat16,
            )
            if profile in ("C", "D") and hasattr(pipe, "enable_sequential_cpu_offload"):
                pipe.enable_sequential_cpu_offload()
            elif hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            self._pipeline = pipe
            self._engine = "diffusers"
            self._loaded_root = root
        except Exception as exc:
            raise RuntimeError(
                "LTX-2.5 runtime requires `ltx-pipelines` (or diffusers with LTX2Pipeline) "
                f"installed in the isolated py312-ltx25 venv. Underlying error: {exc}"
            ) from exc

    def generate(self, payload: dict[str, Any], emit_progress: ProgressFn) -> dict[str, Any]:
        import torch
        from PIL import Image

        models_root = Path(str(payload["models_root"]))
        stage_root = Path(str(payload["stage_root"]))
        root = _resolve_ltx25_root(models_root, stage_root)

        self._ensure_loaded(root, str(payload.get("memory_profile") or "auto"), emit_progress)

        prompt = str(payload["prompt"])
        negative_prompt = str(payload.get("negative_prompt") or "")
        mode = str(payload.get("mode") or "t2v")
        width = int(payload.get("width") or 768)
        height = int(payload.get("height") or 512)
        fps = int(payload.get("fps") or 24)
        num_frames = int(payload.get("num_frames") or 121)
        steps = int(payload.get("steps") or 8)
        guidance = float(payload.get("guidance_scale") or 3.0)
        seed = int(payload.get("seed") or 42)
        generate_audio = bool(payload.get("generate_audio", True))
        enable_sr = bool(payload.get("enable_sr", False))
        out_path = Path(str(payload["output_path"]))
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Ensure dimensions are multiples of 32 and frames follow 8k+1 for LTX-2.5
        width = max(256, (width // 32) * 32)
        height = max(256, (height // 32) * 32)
        num_frames = max(9, ((num_frames - 1) // 8) * 8 + 1)

        images_cond: list[tuple[str, int, float]] = []
        if mode in ("i2v", "flf2v") and payload.get("start_image_path"):
            images_cond.append((str(payload["start_image_path"]), 0, 1.0))
        if mode == "flf2v" and payload.get("end_image_path"):
            images_cond.append((str(payload["end_image_path"]), num_frames - 1, 1.0))

        emit_progress("generating", f"Running LTX-2.5 ({mode.upper()}, {width}x{height}, {num_frames}f)...", 0, steps)

        def _step_callback(step_idx: int, total: int) -> None:
            emit_progress("generating", f"Denoising step {step_idx} / {total}", step_idx, total)

        if self._engine == "ltx_pipelines":
            from ltx_pipelines.utils.media_io import encode_video  # type: ignore[import-not-found]

            video_iter, audio = self._pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                seed=seed,
                height=height,
                width=width,
                num_frames=num_frames,
                frame_rate=float(fps),
                num_inference_steps=steps,
                cfg_guidance_scale=guidance,
                images=images_cond,
                enable_spatial_upscaling=enable_sr,
                generate_audio=generate_audio,
                step_callback=_step_callback,
            )
            emit_progress("post_processing", "Encoding MP4 container...", None, None)
            encode_video(
                video=video_iter,
                fps=fps,
                audio=audio if generate_audio else None,
                output_path=str(out_path),
            )
        else:
            from diffusers.pipelines.ltx2.export_utils import encode_video  # type: ignore[import-not-found]

            generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)

            def _diffusers_cb(_pipe: Any, step: int, _t: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
                _step_callback(step + 1, steps)
                return cb_kwargs

            call_kwargs: dict[str, Any] = {
                "prompt": prompt,
                "negative_prompt": negative_prompt or None,
                "width": width,
                "height": height,
                "num_frames": num_frames,
                "frame_rate": float(fps),
                "num_inference_steps": steps,
                "guidance_scale": guidance,
                "generator": generator,
                "output_type": "np",
                "return_dict": False,
                "callback_on_step_end": _diffusers_cb,
            }
            if mode in ("i2v", "flf2v") and payload.get("start_image_path"):
                call_kwargs["image"] = Image.open(str(payload["start_image_path"])).convert("RGB")
            if mode == "flf2v" and payload.get("end_image_path"):
                call_kwargs["last_image"] = Image.open(str(payload["end_image_path"])).convert("RGB")

            result = self._pipeline(**call_kwargs)
            video = result[0]
            audio = result[1] if (isinstance(result, tuple) and len(result) > 1 and generate_audio) else None
            emit_progress("post_processing", "Encoding MP4 container...", None, None)
            sample_rate = (
                int(getattr(self._pipeline.vocoder.config, "output_sampling_rate", 24000))
                if hasattr(self._pipeline, "vocoder")
                else 24000
            )
            encode_video(
                video[0],
                fps=float(fps),
                audio=audio[0].float().cpu() if audio is not None else None,
                audio_sample_rate=sample_rate,
                output_path=str(out_path),
            )

        self._release_cuda()
        final_w = width * 2 if (enable_sr and self._engine == "ltx_pipelines") else width
        final_h = height * 2 if (enable_sr and self._engine == "ltx_pipelines") else height
        return {
            "output_path": str(out_path),
            "width": final_w,
            "height": final_h,
            "fps": fps,
            "duration_s": round(num_frames / max(fps, 1), 2),
            "has_audio": generate_audio,
        }
