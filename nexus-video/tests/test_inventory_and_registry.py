"""Unit tests for Drive model inventory & capability-driven registry (LTX-2.5 & HunyuanVideo-1.5)."""

from __future__ import annotations

import json
from pathlib import Path

from core.inventory import scan_video_inventory
from core.registry import ModelRegistry
from pipeline.schemas import ClipJobRequest


def _populate_mock_drive(models_root: Path, *, include_ltx_transformer: bool = True, include_qwen25: bool = True) -> None:
    # LTX-2.5
    ltx = models_root / "LTX-2.5"
    (ltx / "vae").mkdir(parents=True, exist_ok=True)
    (ltx / "vae" / "ltx-2.5-video-vae-bf16.safetensors").write_bytes(b"v")
    (ltx / "vae" / "ltx-2.5-audio-vae-bf16.safetensors").write_bytes(b"a")
    (ltx / "latent_upscale_models").mkdir(parents=True, exist_ok=True)
    (ltx / "latent_upscale_models" / "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors").write_bytes(b"u")
    (ltx / "model_patches").mkdir(parents=True, exist_ok=True)
    (ltx / "model_patches" / "ltx-2.5-duration-head-bf16.safetensors").write_bytes(b"d")
    (ltx / "diffusion_models").mkdir(parents=True, exist_ok=True)
    (ltx / "text_encoders").mkdir(parents=True, exist_ok=True)
    if include_ltx_transformer:
        (ltx / "diffusion_models" / "ltx-2.5-22b-distilled-transformer-bf16.safetensors").write_bytes(b"t")
        (ltx / "text_encoders" / "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors").write_bytes(b"g")

    # HunyuanVideo-1.5
    hy = models_root / "HunyuanVideo-1.5"
    (hy / "vae").mkdir(parents=True, exist_ok=True)
    (hy / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"v")
    (hy / "scheduler").mkdir(parents=True, exist_ok=True)
    (hy / "scheduler" / "scheduler_config.json").write_text("{}", encoding="utf-8")
    for var in ("480p_t2v_distilled", "480p_i2v_step_distilled", "720p_t2v", "720p_sr_distilled"):
        d = hy / "transformer" / var
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "diffusion_pytorch_model.safetensors").write_bytes(b"w")
    up = hy / "upsampler" / "720p_sr_distilled"
    up.mkdir(parents=True, exist_ok=True)
    (up / "diffusion_pytorch_model.safetensors").write_bytes(b"up")

    # Encoders
    if include_qwen25:
        q = models_root / "Qwen2.5-VL-7B-Instruct"
        q.mkdir(parents=True, exist_ok=True)
        (q / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
            encoding="utf-8",
        )
        (q / "model-00001-of-00002.safetensors").write_bytes(b"1")
        (q / "model-00002-of-00002.safetensors").write_bytes(b"2")

    b5 = models_root / "byt5-small"
    b5.mkdir(parents=True, exist_ok=True)
    (b5 / "pytorch_model.bin").write_bytes(b"b")
    (models_root / "Glyph-SDXL-v2").mkdir(parents=True, exist_ok=True)
    redux = models_root / "FLUX.1-Redux-dev"
    (redux / "image_encoder").mkdir(parents=True, exist_ok=True)
    (redux / "feature_extractor").mkdir(parents=True, exist_ok=True)

    # FLUX.2-klein-4B
    fk = models_root / "FLUX.2-klein-4B"
    fk.mkdir(parents=True, exist_ok=True)
    (fk / "model_index.json").write_text(json.dumps({"_class_name": "Flux2KleinPipeline"}), encoding="utf-8")
    (fk / "model.safetensors").write_bytes(b"f")


def test_complete_inventory_and_registry(tmp_path: Path) -> None:
    _populate_mock_drive(tmp_path)
    inv = scan_video_inventory(tmp_path, min_file_bytes=False)
    assert inv.ltx25.status == "ready"
    assert inv.ltx25.has_spatial_upscaler is True
    assert inv.hunyuan15.status == "ready"
    assert inv.hunyuan15.has_720p_sr is True
    assert inv.hunyuan15.has_i2v_vision_encoder is True
    assert inv.flux_keyframe.available is True

    reg = ModelRegistry(tmp_path, min_file_bytes=False)
    ids = [m.id for m in reg.list_models()]
    assert ids == ["ltx-2.5", "hunyuan-1.5"]


def test_incomplete_detection_reports_exact_missing_files(tmp_path: Path) -> None:
    _populate_mock_drive(tmp_path, include_ltx_transformer=False, include_qwen25=False)
    reg = ModelRegistry(tmp_path, min_file_bytes=False)
    ltx = reg.get_model("ltx-2.5")
    hy = reg.get_model("hunyuan-1.5")
    assert ltx is not None and ltx.status == "incomplete"
    assert any("ltx-2.5-22b-distilled-transformer" in f for f in ltx.missing_files)
    assert hy is not None and hy.status == "incomplete"
    assert any("Qwen2.5-VL-7B-Instruct" in f for f in hy.missing_files)


def test_capability_validation_rejects_unsupported_options(tmp_path: Path) -> None:
    _populate_mock_drive(tmp_path)
    reg = ModelRegistry(tmp_path, min_file_bytes=False)

    # HunyuanVideo-1.5 does not support audio or FLF2V
    bad_hy = ClipJobRequest(model_id="hunyuan-1.5", mode="flf2v", prompt="test", generate_audio=True)
    errs = reg.validate_request(bad_hy)
    assert any("flf2v" in e.lower() for e in errs)
    assert any("audio" in e.lower() for e in errs)

    # LTX-2.5 FLF2V requires both start & end images
    bad_ltx = ClipJobRequest(model_id="ltx-2.5", mode="flf2v", prompt="test", start_image_id="upl_1")
    errs_ltx = reg.validate_request(bad_ltx)
    assert any("start image and an end image" in e.lower() for e in errs_ltx)

    # Valid LTX-2.5 T2V + audio
    ok_ltx = ClipJobRequest(model_id="ltx-2.5", mode="t2v", prompt="a calm sea", generate_audio=True)
    assert reg.validate_request(ok_ltx) == []
