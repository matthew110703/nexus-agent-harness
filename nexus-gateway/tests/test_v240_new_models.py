"""Unit tests for v2.4.0 integrations: Mistral Small 3.2 GGUF, FLUX.1-dev + LoRA, and official FLUX.2-dev."""

from __future__ import annotations

import base64
import io
import json
import struct
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_GW_SRC = _REPO_ROOT / "nexus-gateway" / "src"
_COLAB_DIR = _REPO_ROOT / "colab"
for _p in (_GW_SRC, _COLAB_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import model_inventory  # noqa: E402
import staging  # noqa: E402
from adapters.tool_calls import create_tool_parser, has_native_tool_parser  # noqa: E402
from core.capabilities import build_model_capability_profile  # noqa: E402
from core.memory_planner import GIB, plan_gguf_memory  # noqa: E402
from models.base import (  # noqa: E402
    SelectedImageSpec,
    SelectedLanguageSpec,
    load_dedicated_image_runtime,
    load_dedicated_language_runtime,
)
from models.gguf_metadata import (  # noqa: E402
    GgufHeaderInfo,
    read_gguf_header,
    resolve_gguf_implementation,
)
from models.image.flux1_dev import (  # noqa: E402
    Flux1DevImageModel,
    discover_embedded_lora,
    resolve_flux1_dev_params,
    resolve_lora_weight_file,
)
from models.image.flux2_dev import (  # noqa: E402
    Flux2DevImageModel,
    is_prequantized_flux2_checkpoint,
    resolve_flux2_dev_params,
)


def _write_synthetic_gguf(path: Path, kv: dict[str, Any], *, min_size: int = 0) -> None:
    """Write a minimal valid GGUF v3 binary header for unit testing."""
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 0, len(kv)))
    for key, val in kv.items():
        kbytes = key.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kbytes)))
        buf.extend(kbytes)
        if isinstance(val, str):
            vbytes = val.encode("utf-8")
            buf.extend(struct.pack("<IQ", 8, len(vbytes)))
            buf.extend(vbytes)
        elif isinstance(val, int):
            buf.extend(struct.pack("<II", 4, val))
        else:
            raise TypeError(f"Unsupported test GGUF value type: {type(val)}")
    if min_size > len(buf):
        buf.extend(b"\x00" * (min_size - len(buf)))
    path.write_bytes(bytes(buf))


def _make_fake_diffusers_dir(root: Path, class_name: str, *, include_root_monolith: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": class_name,
                "transformer": ["diffusers", "FluxTransformer2DModel"],
                "vae": ["diffusers", "AutoencoderKL"],
                "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
            }
        ),
        encoding="utf-8",
    )
    for comp in ("transformer", "vae", "scheduler"):
        cdir = root / comp
        cdir.mkdir(exist_ok=True)
        (cdir / "config.json").write_text("{}", encoding="utf-8")
    if include_root_monolith:
        # Simulate a tiny marker file; staging test patches threshold or checks behavior directly.
        (root / "flux1-dev.safetensors").write_bytes(b"0" * 1024)
    return root


# ---------------------------------------------------------------------------
# 1. Mistral Small 3.2 24B GGUF (`gguf_mistral`)
# ---------------------------------------------------------------------------


def test_mistral_gguf_disambiguated_from_llama_architecture(tmp_path: Path) -> None:
    gguf_file = tmp_path / "Mistral-Small-3.2-24B-Ultra-Uncensored-Heretic-Q4_K_M.gguf"
    _write_synthetic_gguf(
        gguf_file,
        {
            "general.architecture": "llama",
            "general.name": "Mistral-Small-3.2-24B-Ultra-Uncensored-Heretic",
            "general.file_type": 15,  # Q4_K_M
            "llama.block_count": 40,
            "llama.context_length": 131072,
            "tokenizer.chat_template": "[SYSTEM_PROMPT]{{ system }}[/SYSTEM_PROMPT][AVAILABLE_TOOLS]{{ tools }}[/AVAILABLE_TOOLS][INST]{{ msg }}[/INST]",
        },
    )
    hdr = read_gguf_header(gguf_file)
    assert hdr is not None
    assert hdr.architecture == "llama"
    assert hdr.quantization == "Q4_K_M"
    assert hdr.block_count == 40
    assert hdr.template_style == "mistral"
    assert hdr.template_has_tools is True

    # Must route to `gguf_mistral` (NEVER `gguf_llama3`!)
    impl = resolve_gguf_implementation(
        hdr.architecture,
        "Mistral-Small-3.2-24B-Ultra-Uncensored-Heretic-Q4_K_M",
        header_name=hdr.name,
        template_style=hdr.template_style,
    )
    assert impl == "gguf_mistral"

    # Even if folder name is generic, Mistral template or header_name disambiguates it.
    assert resolve_gguf_implementation("llama", "custom-model", header_name="Mistral-Small-3.2") == "gguf_mistral"
    assert resolve_gguf_implementation("llama", "custom-model", template_style="mistral") == "gguf_mistral"
    # True Llama 3 models still route to `gguf_llama3`.
    assert resolve_gguf_implementation("llama", "Llama-3.1-70B-Q3_K_M", template_style="llama3") == "gguf_llama3"


def test_mistral_capability_profile_and_template_fallback(tmp_path: Path) -> None:
    lang = SelectedLanguageSpec(
        id="Mistral-Small-3.2-24B-Ultra-Uncensored-Heretic-Q4_K_M",
        display_name="Mistral Small 3.2 24B",
        model_path=str(tmp_path),
        implementation="gguf_mistral",
        architecture="llama",
        quantization="Q4_K_M",
        n_ctx=16384,
    )
    # With native tool template -> no override needed
    hdr_with_tools = GgufHeaderInfo(
        architecture="llama",
        quantization="Q4_K_M",
        template_has_tools=True,
        template_style="mistral",
    )
    prof_native = build_model_capability_profile(lang, gguf_header=hdr_with_tools)
    assert prof_native.tool_temperature == 0.15
    assert "</s>" in prof_native.stop_sequences
    assert "[INST]" in prof_native.stop_sequences
    assert prof_native.template_override_name is None

    # Without tool template -> falls back to curated `mistral_small_3_2_nexus.jinja`
    hdr_no_tools = GgufHeaderInfo(
        architecture="llama",
        quantization="Q4_K_M",
        template_has_tools=False,
        template_style="unknown",
    )
    prof_fallback = build_model_capability_profile(lang, gguf_header=hdr_no_tools)
    assert prof_fallback.template_override_name == "mistral_small_3_2_nexus.jinja"
    tpl_path = _GW_SRC / "templates" / "mistral_small_3_2_nexus.jinja"
    assert tpl_path.is_file()


def test_mistral_tool_call_stream_parser_v7_and_json_array() -> None:
    assert has_native_tool_parser("gguf_mistral")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "nexus_generate_image",
                "parameters": {
                    "type": "object",
                    "properties": {"prompt": {"type": "string"}},
                    "required": ["prompt"],
                },
            },
        }
    ]

    # Case A: Mistral Small 3.2 `[TOOL_CALLS]name[ARGS]{...}` format streamed chunk-by-chunk
    parser = create_tool_parser("gguf_mistral")
    emitted: list[str] = []
    chunks = [
        "Sure! ",
        "[TOOL_",
        "CALLS]nexus_generate_image",
        "[ARGS]",
        '{"prompt": "neon cyberpunk street"}',
        "</s>",
    ]
    for ch in chunks:
        delta = parser.feed(ch)
        if delta.content:
            emitted.append(delta.content)
    res = parser.finish(tools)
    assert "".join(emitted).strip() == "Sure!"
    assert "[TOOL_CALLS]" not in res.text
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].name == "nexus_generate_image"
    assert res.tool_calls[0].arguments == {"prompt": "neon cyberpunk street"}

    # Case B: Classic Mistral `[TOOL_CALLS][{"name": ..., "arguments": ...}]`
    parser2 = create_tool_parser("gguf_mistral")
    parser2.feed('[TOOL_CALLS][{"name": "nexus_generate_image", "arguments": {"prompt": "sunset"}}]')
    res2 = parser2.finish(tools)
    assert len(res2.tool_calls) == 1
    assert res2.tool_calls[0].arguments == {"prompt": "sunset"}


def test_mistral_memory_plan_across_l4_a100_40_a100_80() -> None:
    weight_bytes = int(14.3 * GIB)
    # Colab L4 (22.5 GiB): full GPU RECOMMENDED
    l4 = plan_gguf_memory(
        weight_bytes=weight_bytes,
        architecture="llama",
        block_count=40,
        max_model_ctx=131072,
        total_vram_bytes=int(22.5 * GIB),
        available_ram_bytes=int(50 * GIB),
        cpu_count=12,
        image_min_vram_gib=14.0,
    )
    assert l4.tier == "RECOMMENDED"
    assert l4.n_gpu_layers == 999
    assert l4.n_ctx >= 16384
    assert l4.can_coreside_image is False

    # Colab A100-40GB: full GPU RECOMMENDED with 32k context
    a100_40 = plan_gguf_memory(
        weight_bytes=weight_bytes,
        architecture="llama",
        block_count=40,
        max_model_ctx=131072,
        total_vram_bytes=int(40 * GIB),
        available_ram_bytes=int(80 * GIB),
        cpu_count=12,
        image_min_vram_gib=14.0,
    )
    assert a100_40.tier == "RECOMMENDED"
    assert a100_40.n_ctx == 32768
    assert a100_40.can_coreside_image is True

    # Colab A100-80GB: full GPU RECOMMENDED + co-resides with FLUX.2-dev (20 GiB)
    a100_80 = plan_gguf_memory(
        weight_bytes=weight_bytes,
        architecture="llama",
        block_count=40,
        max_model_ctx=131072,
        total_vram_bytes=int(80 * GIB),
        available_ram_bytes=int(160 * GIB),
        cpu_count=12,
        image_min_vram_gib=20.0,
    )
    assert a100_80.tier == "RECOMMENDED"
    assert a100_80.n_ctx == 32768
    assert a100_80.can_coreside_image is True


def test_load_dedicated_mistral_runtime_instantiates(tmp_path: Path) -> None:
    rt = load_dedicated_language_runtime(
        implementation="gguf_mistral",
        model_id="Mistral-Small-3.2-24B-Ultra-Uncensored-Heretic-Q4_K_M",
        model_path=tmp_path,
        architecture="llama",
        runtime_options={"n_ctx": 16384, "n_gpu_layers": 999},
    )
    assert rt.implementation == "gguf_mistral"


# ---------------------------------------------------------------------------
# 2. FLUX.1-dev + Shar514/Flux-Uncensored-V2 LoRA & Official FLUX.2-dev
# ---------------------------------------------------------------------------


def test_inventory_detects_flux1_dev_flux2_dev_and_standalone_lora(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Avoid importing real diffusers in unit test environment
    monkeypatch.setattr(model_inventory.importlib.util, "find_spec", lambda _name: None)

    models_root = tmp_path / "models"
    _make_fake_diffusers_dir(models_root / "FLUX.1-dev", "FluxPipeline")
    _make_fake_diffusers_dir(models_root / "FLUX.2-dev", "Flux2Pipeline")

    lora_dir = models_root / "Flux-Uncensored-V2"
    lora_dir.mkdir(parents=True)
    (lora_dir / "lora.safetensors").write_bytes(b"LORA" * 1024)

    inv = model_inventory.inspect_drive_models(models_root, total_vram_bytes=int(22.5 * GIB))
    img_by_id = {m.id: m for m in inv.image_models}
    assert "FLUX.1-dev" in img_by_id
    assert img_by_id["FLUX.1-dev"].implementation == "flux1_dev"
    assert img_by_id["FLUX.1-dev"].default_steps == 28
    assert img_by_id["FLUX.1-dev"].min_vram_gib == 14.0
    assert img_by_id["FLUX.1-dev"].fits_current_gpu is True

    assert "FLUX.2-dev" in img_by_id
    assert img_by_id["FLUX.2-dev"].implementation == "flux2_dev"
    assert img_by_id["FLUX.2-dev"].default_steps == 28
    assert img_by_id["FLUX.2-dev"].min_vram_gib == 20.0
    assert img_by_id["FLUX.2-dev"].fits_current_gpu is True

    lora_by_id = {m.id: m for m in inv.lora_adapters}
    assert "Flux-Uncensored-V2" in lora_by_id
    assert lora_by_id["Flux-Uncensored-V2"].role == "lora"

    report = model_inventory.format_inventory_report(inv, gpu_summary="L4 22.5 GiB")
    assert "Selectable Image LoRA Adapters (1):" in report
    assert "Flux-Uncensored-V2" in report


def test_lora_weight_resolution_and_embedded_discovery(tmp_path: Path) -> None:
    lora_dir = tmp_path / "Flux-Uncensored-V2"
    lora_dir.mkdir()
    (lora_dir / "lora.safetensors").write_bytes(b"weights")
    resolved_dir, weight_name = resolve_lora_weight_file(lora_dir)
    assert resolved_dir == lora_dir
    assert weight_name == "lora.safetensors"

    model_dir = tmp_path / "FLUX.1-dev"
    (model_dir / "loras").mkdir(parents=True)
    embedded = model_dir / "loras" / "flux_uncensored_v2.safetensors"
    embedded.write_bytes(b"weights")
    assert discover_embedded_lora(model_dir) == embedded


def test_flux1_and_flux2_param_validation() -> None:
    p1 = resolve_flux1_dev_params(quality="detailed")
    assert (p1["width"], p1["height"], p1["steps"], p1["guidance_scale"]) == (1024, 1024, 28, 3.5)
    p2 = resolve_flux2_dev_params(quality="maximum")
    assert (p2["width"], p2["height"], p2["steps"], p2["guidance_scale"]) == (1024, 1024, 50, 4.0)
    with pytest.raises(ValueError):
        resolve_flux1_dev_params(num_images=2)
    with pytest.raises(ValueError):
        resolve_flux2_dev_params(width=500)


def test_selected_image_spec_roundtrip_with_lora() -> None:
    spec = SelectedImageSpec(
        id="FLUX.1-dev",
        display_name="FLUX.1-dev",
        model_path="/content/staged/FLUX.1-dev",
        implementation="flux1_dev",
        architecture="FluxPipeline",
        default_steps=28,
        min_vram_gib=14.0,
        lora_id="Flux-Uncensored-V2",
        lora_path="/content/staged/lora_Flux-Uncensored-V2",
        lora_scale=0.9,
    )
    rebuilt = SelectedImageSpec.from_dict(spec.to_dict())
    assert rebuilt.lora_id == "Flux-Uncensored-V2"
    assert rebuilt.lora_path == "/content/staged/lora_Flux-Uncensored-V2"
    assert rebuilt.lora_scale == 0.9


def test_flux1_dev_mocked_load_lora_and_generate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image

    model_dir = _make_fake_diffusers_dir(tmp_path / "FLUX.1-dev", "FluxPipeline")
    lora_dir = tmp_path / "Flux-Uncensored-V2"
    lora_dir.mkdir()
    (lora_dir / "lora.safetensors").write_bytes(b"lora")

    calls: dict[str, Any] = {"lora": None, "offload": False, "to_cuda": False, "generate_kwargs": None}

    class FakeVae:
        def enable_slicing(self) -> None:
            calls["vae_slicing"] = True

        def enable_tiling(self) -> None:
            calls["vae_tiling"] = True

    class FakePipe:
        vae = FakeVae()

        def to(self, dev: str) -> "FakePipe":
            calls["to_cuda"] = dev == "cuda"
            return self

        def enable_model_cpu_offload(self) -> None:
            calls["offload"] = True

        def load_lora_weights(self, path: str, *, weight_name: str = "") -> None:
            calls["lora"] = (path, weight_name)

        def __call__(self, **kwargs: Any) -> Any:
            calls["generate_kwargs"] = kwargs
            cb = kwargs.get("callback_on_step_end")
            if cb:
                cb(self, 0, None, {})
            img = Image.new("RGB", (64, 64), color=(10, 20, 30))
            return types.SimpleNamespace(images=[img])

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
    fake_torch.float16 = "fp16"  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        is_bf16_supported=lambda: True,
        mem_get_info=lambda _idx=0: (30 * GIB, 40 * GIB),  # A100-40GB -> bf16_cpu_offload
    )

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.FluxPipeline = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *_a, **_kw: FakePipe()
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    rt = load_dedicated_image_runtime(
        implementation="flux1_dev",
        model_id="FLUX.1-dev",
        model_path=model_dir,
        architecture="FluxPipeline",
        runtime_options={"lora_path": str(lora_dir), "lora_scale": 0.85},
    )
    assert isinstance(rt, Flux1DevImageModel)
    rt.load()
    assert rt.loaded_mode == "bf16_cpu_offload"
    assert rt.lora_loaded is True
    assert calls["offload"] is True
    assert calls["lora"] == (str(lora_dir), "lora.safetensors")

    progress_events: list[dict[str, Any]] = []
    out = rt.generate({"prompt": "cinematic portrait", "steps": 4}, on_progress=progress_events.append)
    assert out["lora_loaded"] is True
    assert calls["generate_kwargs"]["joint_attention_kwargs"] == {"scale": 0.85}
    assert len(progress_events) == 1
    assert base64.b64decode(out["b64_png"]).startswith(b"\x89PNG")


def test_flux2_dev_mocked_prequantized_and_reference_edit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image

    model_dir = _make_fake_diffusers_dir(tmp_path / "FLUX.2-dev", "Flux2Pipeline")
    (model_dir / "transformer" / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "bitsandbytes"}}),
        encoding="utf-8",
    )
    assert is_prequantized_flux2_checkpoint(model_dir) is True

    captured: dict[str, Any] = {}

    class FakeFlux2Pipe:
        def enable_model_cpu_offload(self) -> None:
            captured["offload"] = True

        def __call__(self, **kwargs: Any) -> Any:
            captured["kwargs"] = kwargs
            return types.SimpleNamespace(images=[Image.new("RGB", (64, 64), color=(50, 60, 70))])

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
    fake_torch.float16 = "fp16"  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        is_bf16_supported=lambda: True,
        mem_get_info=lambda _idx=0: (20 * GIB, 22 * GIB),  # Colab L4
    )
    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.Flux2Pipeline = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *_a, **_kw: FakeFlux2Pipe()
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    rt = Flux2DevImageModel(model_id="FLUX.2-dev", model_path=model_dir)
    rt.load()
    assert rt.loaded_mode == "prequantized_cpu_offload"
    assert captured["offload"] is True

    # Encode a tiny reference PNG for img2img conditioning
    ref_buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(255, 0, 0)).save(ref_buf, format="PNG")
    ref_b64 = base64.b64encode(ref_buf.getvalue()).decode("ascii")

    out = rt.generate({"prompt": "make it night", "steps": 4, "reference_image_b64": ref_b64})
    assert "image" in captured["kwargs"]
    assert out["model"] == "FLUX.2-dev"
    assert base64.b64decode(out["b64_png"]).startswith(b"\x89PNG")


def test_staging_stages_lora_alongside_image_model(tmp_path: Path) -> None:
    lang_src = tmp_path / "drive" / "Mistral-Small-3.2-24B"
    lang_src.mkdir(parents=True)
    (lang_src / "model.gguf").write_bytes(b"GGUF" + b"\x00" * 1024)

    img_src = _make_fake_diffusers_dir(tmp_path / "drive" / "FLUX.1-dev", "FluxPipeline")
    lora_src = tmp_path / "drive" / "Flux-Uncensored-V2"
    lora_src.mkdir(parents=True)
    (lora_src / "lora.safetensors").write_bytes(b"LORA" * 256)

    lang_cand = model_inventory.InventoryCandidate(
        id="Mistral-Small-3.2-24B",
        role="language",
        source_path=str(lang_src),
        implementation="gguf_mistral",
        architecture="llama",
    )
    img_cand = model_inventory.InventoryCandidate(
        id="FLUX.1-dev",
        role="image",
        source_path=str(img_src),
        implementation="flux1_dev",
        architecture="FluxPipeline",
        default_steps=28,
        min_vram_gib=14.0,
        lora_id="Flux-Uncensored-V2",
        lora_source_path=str(lora_src),
        lora_scale=0.85,
    )

    stage_root = tmp_path / "staged"
    cfg = staging.stage_selected_models(
        local_stage_root=stage_root,
        language_candidate=lang_cand,
        image_candidate=img_cand,
        min_free_margin_bytes=0,
        transport="fuse",
    )
    assert cfg.language_model.implementation == "gguf_mistral"
    assert cfg.image_model is not None
    assert cfg.image_model.implementation == "flux1_dev"
    assert cfg.image_model.lora_id == "Flux-Uncensored-V2"
    assert cfg.image_model.lora_path is not None
    assert (Path(cfg.image_model.lora_path) / "lora.safetensors").is_file()


def test_ensure_compatible_torchao_upgrades_or_uninstalls_stale_010(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.metadata
    import runtime_deps  # type: ignore[import-not-found]

    versions = iter(["0.10.0", "0.10.0"])
    monkeypatch.setattr(importlib.metadata, "version", lambda _pkg: next(versions))
    cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: Any) -> Any:
        cmds.append(cmd)
        return types.SimpleNamespace(returncode=1 if "install" in cmd else 0)

    monkeypatch.setattr(runtime_deps.subprocess, "run", fake_run)
    runtime_deps.ensure_compatible_torchao()
    assert any("torchao>=0.16.0" in c for c in cmds)
    assert any("uninstall" in c and "torchao" in c for c in cmds)


def test_capability_grounding_image_prompt_rules_flux_lora_and_sdxl(tmp_path: Path) -> None:
    from core.capabilities import build_capability_grounding

    lang = SelectedLanguageSpec(
        id="Mistral-Small-3.2-24B-Ultra-Uncensored-Heretic-Q4_K_M",
        display_name="Mistral Small 3.2 24B",
        model_path=str(tmp_path),
        implementation="gguf_mistral",
        architecture="llama",
    )
    flux_img = SelectedImageSpec(
        id="FLUX.1-dev",
        display_name="FLUX.1-dev",
        model_path=str(tmp_path),
        implementation="flux1_dev",
        architecture="FluxPipeline",
        lora_id="Flux-Uncensored-V2",
    )
    flux_grounding = build_capability_grounding(build_model_capability_profile(lang, img_spec=flux_img))
    assert "Image Prompting Rules (FLUX.1-dev)" in flux_grounding
    assert "natural-language" in flux_grounding
    assert "Flux-Uncensored-V2" in flux_grounding
    assert "/img " in flux_grounding

    sdxl_img = SelectedImageSpec(
        id="LUSTIFY-v2.0",
        display_name="LUSTIFY-v2.0",
        model_path=str(tmp_path),
        implementation="sdxl",
        architecture="StableDiffusionXLPipeline",
    )
    sdxl_grounding = build_capability_grounding(build_model_capability_profile(lang, img_spec=sdxl_img))
    assert "Image Prompting Rules (LUSTIFY-v2.0)" in sdxl_grounding
    assert "comma-separated" in sdxl_grounding
