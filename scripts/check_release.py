"""Check metadata and distribution contents without importing the neural runtime."""

import argparse
import ast
from email.parser import Parser
from pathlib import Path
import re
import tarfile
import zipfile
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pyroller import __version__


def declared_version(source, variable="__version__"):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == variable
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing {variable} in package source")


def project_version(source):
    match = re.search(r'^version\s*=\s*"([^"]+)"\s*$', source, re.MULTILINE)
    if match is None:
        raise ValueError("Missing project version")
    return match[1]


def check(folder, tag=None):
    root = Path(__file__).resolve().parents[1]
    assert project_version((root / "pyproject.toml").read_text()) == __version__, (
        "Source versions disagree"
    )
    if tag is not None:
        assert tag == "v" + __version__, (
            f"Release tag must be v{__version__}, got {tag!r}"
        )
    files = sorted(Path(folder).glob("*"))
    wheels = [p for p in files if p.suffix == ".whl"]
    sources = [p for p in files if p.name.endswith(".tar.gz")]
    assert wheels and sources, "Build both wheel and sdist first"
    for path in wheels + sources:
        if path.suffix == ".whl":
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
                metadata = Parser().parsestr(
                    archive.read(
                        next(n for n in names if n.endswith("/METADATA"))
                    ).decode()
                )
                assert metadata["Version"] == __version__
                assert (
                    declared_version(archive.read("pyroller/__init__.py").decode())
                    == __version__
                )
                assert "pyroller/cli.py" in names and "pyroller/protocol.py" in names
                assert all(
                    n in names
                    for n in (
                        "pyroller/lyrics.py",
                        "pyroller/preflight.py",
                        "pyroller/cli_args.py",
                        "pyroller/cli_config.py",
                        "pyroller/cli_commands.py",
                        "pyroller/cli_output.py",
                        "pyroller/errors.py",
                        "pyroller/llm/pipeline.py",
                        "pyroller/llm/prompts.py",
                        "pyroller/llm/correspondence.py",
                    )
                )
                assert any(
                    "pyroller/hybrid/_alignment." in n and n.endswith((".so", ".pyd"))
                    for n in names
                )
        else:
            with tarfile.open(path) as archive:
                members = {n.split("/", 1)[-1]: n for n in archive.getnames()}
                names = list(members)
                metadata = Parser().parsestr(
                    archive.extractfile(members["PKG-INFO"]).read().decode()
                )
                assert metadata["Version"] == __version__
                assert (
                    declared_version(
                        archive.extractfile(members["pyroller/__init__.py"])
                        .read()
                        .decode()
                    )
                    == __version__
                )
                assert (
                    project_version(
                        archive.extractfile(members["pyproject.toml"]).read().decode()
                    )
                    == __version__
                )
                assert (
                    "docs/PROTOCOL_V2.md" in names
                    and "docs/protocol-v2/request.schema.json" in names
                )
                assert "pyroller/hybrid/native.cpp" in names
        for name in names:
            assert name != "pyroller/llm_alignment.py", (
                "Obsolete combined LLM module leaked into distribution"
            )
            assert not re.search(
                r"(^|/)(artifacts|py-roller-artifacts|src-reconstruct|\.venv|__pycache__)(/|$)",
                name,
            ), name
            assert not name.startswith(
                (
                    "pyroller/transcriber/",
                    "pyroller/pipeline/",
                    "pyroller/aligner/",
                    "pyroller/cli/",
                )
            ), name
            assert not name.endswith(
                (".mp3", ".wav", ".flac", ".bin", ".safetensors")
            ), name
        print(f"OK {path.name}: {len(names)} entries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dist", nargs="?", default="dist")
    parser.add_argument(
        "--tag", help="Require the release tag to match source and package versions"
    )
    args = parser.parse_args()
    check(args.dist, args.tag)
