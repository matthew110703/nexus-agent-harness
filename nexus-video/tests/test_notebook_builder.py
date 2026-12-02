"""Verify Nexus Video Studio notebook builder emits valid nbformat v4 JSON and AST-clean Python."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from video.build_video_v100_notebook import build_video_v100_notebook, write_notebook


def test_notebook_builder_valid_python_and_no_wan(tmp_path: Path) -> None:
    nb = build_video_v100_notebook()
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8

    all_source = []
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        all_source.append(src)
        if cell["cell_type"] == "code":
            ast.parse(src)

    combined = "\n".join(all_source).lower()
    assert "ltx-2.5" in combined
    assert "hunyuanvideo-1.5" in combined
    assert "7865" in combined
    assert "wan2.2" not in combined

    out = write_notebook(tmp_path / "test_nb.ipynb")
    parsed = json.loads(out.read_text(encoding="utf-8"))
    assert len(parsed["cells"]) == len(nb["cells"])
