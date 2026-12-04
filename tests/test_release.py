import importlib.util
import io
from pathlib import Path
import tarfile
import zipfile

import pytest

from pyroller import __version__


def checker():
    path = Path(__file__).resolve().parents[1] / "scripts/check_release.py"
    spec = importlib.util.spec_from_file_location("release_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def distributions(
    folder,
    *,
    wheel_metadata=None,
    wheel_source=None,
    sdist_metadata=None,
    sdist_source=None,
    sdist_project=None,
):
    init = lambda version: f'__version__ = "{version}"'
    wheel = {
        "py_roller.dist-info/METADATA": f"Metadata-Version: 2.1\nVersion: {wheel_metadata or __version__}\n",
        "pyroller/__init__.py": init(wheel_source or __version__),
        **{
            name: ""
            for name in (
                "pyroller/cli.py",
                "pyroller/protocol.py",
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
                "pyroller/hybrid/_alignment.test.so",
            )
        },
    }
    with zipfile.ZipFile(folder / "py_roller.whl", "w") as archive:
        for name, data in wheel.items():
            archive.writestr(name, data)
    source = {
        "PKG-INFO": f"Metadata-Version: 2.1\nVersion: {sdist_metadata or __version__}\n",
        "pyroller/__init__.py": init(sdist_source or __version__),
        "pyproject.toml": f'[project]\nversion = "{sdist_project or __version__}"\n',
        **{
            name: ""
            for name in (
                "docs/PROTOCOL_V2.md",
                "docs/protocol-v2/request.schema.json",
                "pyroller/hybrid/native.cpp",
            )
        },
    }
    with tarfile.open(folder / "py_roller.tar.gz", "w:gz") as archive:
        for name, value in source.items():
            data = value.encode()
            member = tarfile.TarInfo("py_roller/" + name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


def test_release_tag_and_all_package_versions_agree(tmp_path):
    distributions(tmp_path)
    check = checker().check
    check(tmp_path, "v" + __version__)
    with pytest.raises(AssertionError, match="Release tag"):
        check(tmp_path, "v9.99.99")


@pytest.mark.parametrize(
    "field",
    [
        "wheel_metadata",
        "wheel_source",
        "sdist_metadata",
        "sdist_source",
        "sdist_project",
    ],
)
def test_mismatched_distribution_version_rejected(tmp_path, field):
    distributions(tmp_path, **{field: "9.99.99"})
    with pytest.raises(AssertionError):
        checker().check(tmp_path)
