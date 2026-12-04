"""Production has one lyric contract and never imports local research tools."""

import ast
from pathlib import Path

import pyroller
from pyroller.lyrics import lyric_inventory, ordered_lines


def test_shared_lyric_identity_preserves_order_repeats_and_original_indices():
    text = "[Verse]\na\n\na"
    assert len(lyric_inventory(text)) == 1
    ordered = ordered_lines(text)
    assert [r["input_line_index"] for r in ordered] == [1, 3]
    assert ordered[0]["line_id"] == ordered[1]["line_id"]
    assert ordered[0]["occurrence_id"] != ordered[1]["occurrence_id"]


def test_production_imports_no_research_or_legacy_tree():
    root = Path(pyroller.__file__).resolve().parent
    sources = list(root.rglob("*.py"))
    assert sources, "No installed production modules were inspected"
    for source in sources:
        for node in ast.walk(ast.parse(source.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            assert not any(
                n.split(".")[0] in ("research", "src_reconstruct") for n in names
            ), source


def test_llm_pipeline_does_not_import_whisper_search_settings():
    source = Path(pyroller.__file__).resolve().parent / "llm/pipeline.py"
    imports = [
        node.module
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.ImportFrom)
    ]
    assert (
        "hybrid.config" not in imports
        and "hybrid.ordered" not in imports
        and "hybrid.matching" not in imports
    )
