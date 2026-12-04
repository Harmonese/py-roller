"""Check public docs without running downloads, inference or API calls."""

import argparse
import ast
from contextlib import redirect_stderr, redirect_stdout
import inspect
import io
import json
from pathlib import Path
import re
import shlex
import sys
from urllib.parse import unquote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyroller.cli_args import parser
from pyroller.cli_config import defaults, validate_options
from pyroller.config import EngineConfig
import pyroller


FENCE = re.compile("^ {0,3}(" + chr(96) + r"{3,}|~{3,})([^\s]*)\s*$")
LINK = re.compile(r"!?\[[^\]\n]*\]\((<[^>]+>|[^\s)]+)(?:\s+\"[^\"]*\")?\)")
HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.+?)\s*#*\s*$")


def markdown_parts(text):
    """Return prose and fenced examples; supported docs use simple fences."""
    prose, blocks, body = [], [], []
    opened = None
    for number, line in enumerate(text.splitlines(), 1):
        match = FENCE.match(line)
        if opened is None:
            if match:
                opened = (match[1][0], len(match[1]), match[2], number)
                body = []
            else:
                prose.append(line)
        elif (
            match
            and match[1][0] == opened[0]
            and len(match[1]) >= opened[1]
            and not match[2]
        ):
            blocks.append((opened[2], "\n".join(body), opened[3] + 1))
            opened = None
        else:
            body.append(line)
    if opened is not None:
        raise ValueError(f"Unclosed code fence at line {opened[3]}")
    return "\n".join(prose), blocks


def heading_ids(text):
    counts, result = {}, set()
    for line in markdown_parts(text)[0].splitlines():
        match = HEADING.match(line)
        if match:
            title = re.sub(r"<[^>]*>", "", match[1]).lower()
            title = re.sub(r"[^\w\- ]", "", title).replace(" ", "-")
            count = counts.get(title, 0)
            counts[title] = count + 1
            result.add(title + (f"-{count}" if count else ""))
    result.update(re.findall(r'<a\s+id="([^"]+)"', text))
    return result


def align_signature():
    source = Path(pyroller.__file__).parent / "runtime.py"
    node = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "align"
    )
    arguments = node.args
    positional = arguments.posonlyargs + arguments.args
    start = len(positional) - len(arguments.defaults)
    parameters = [
        inspect.Parameter(
            arg.arg,
            inspect.Parameter.POSITIONAL_ONLY
            if index < len(arguments.posonlyargs)
            else inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=None if index >= start else inspect.Parameter.empty,
        )
        for index, arg in enumerate(positional)
    ]
    if arguments.vararg:
        parameters.append(
            inspect.Parameter(arguments.vararg.arg, inspect.Parameter.VAR_POSITIONAL)
        )
    for arg, default in zip(arguments.kwonlyargs, arguments.kw_defaults):
        parameters.append(
            inspect.Parameter(
                arg.arg,
                inspect.Parameter.KEYWORD_ONLY,
                default=inspect.Parameter.empty if default is None else None,
            )
        )
    if arguments.kwarg:
        parameters.append(
            inspect.Parameter(arguments.kwarg.arg, inspect.Parameter.VAR_KEYWORD)
        )
    return inspect.Signature(parameters)


def sample_value(node):
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "Path"
        and len(node.args) == 1
        and not node.keywords
    ):
        return Path(ast.literal_eval(node.args[0]))
    return ast.literal_eval(node)


def check_python(code, signature):
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id not in ("align", "EngineConfig"):
            continue
        if any(isinstance(a, ast.Starred) for a in node.args) or any(
            kw.arg is None for kw in node.keywords
        ):
            raise ValueError("Document explicit arguments instead of expanded calls")
        target = (
            signature if node.func.id == "align" else inspect.signature(EngineConfig)
        )
        target.bind(
            *[None for _ in node.args], **{kw.arg: None for kw in node.keywords}
        )
        if node.func.id == "EngineConfig":
            values = {kw.arg: sample_value(kw.value) for kw in node.keywords}
            EngineConfig(**(defaults() | values))


def cli_commands(code):
    for line in code.replace("\\\n", " ").splitlines():
        tokens = shlex.split(line, comments=True)
        if not tokens:
            continue
        if tokens[0] == "py-roller":
            yield tokens[1:]
        elif len(tokens) >= 3 and tokens[1:3] == ["-m", "pyroller"]:
            yield tokens[3:]


def check_command(arguments, root):
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        try:
            args = parser().parse_args(arguments)
        except SystemExit as exc:
            if exc.code != 0:
                raise ValueError(
                    "CLI does not accept: " + shlex.join(arguments)
                ) from None
            return
    if args.command == "config" and args.config_action in ("set", "unset"):
        if args.key not in EngineConfig.__dataclass_fields__:
            raise ValueError("Unknown config key: " + args.key)
        if args.config_action == "set":
            value = args.value
            if (
                args.key in ("previews", "offline", "cpu_threads", "llm_timeout")
                or value == "null"
            ):
                value = json.loads(value)
            validate_options({args.key: value}, base=root)


def validators(root):
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource

    directory = root / "docs/protocol-v2"
    schemas = list(directory.glob("*.schema.json"))
    if not schemas:
        raise ValueError("Protocol schemas are missing")
    registry = Registry().with_resources(
        (p.as_uri(), Resource.from_contents(json.loads(p.read_text()))) for p in schemas
    )
    return {
        kind: Draft202012Validator(
            {"$ref": (directory / name).as_uri() + fragment}, registry=registry
        )
        for kind, name, fragment in (
            ("request", "request.schema.json", ""),
            ("alignment", "alignment.schema.json", ""),
            ("event", "event.schema.json", ""),
            ("line", "alignment.schema.json", "#/$defs/line"),
        )
    }


def check_json(data, checks):
    if not isinstance(data, dict):
        return
    if "protocol_version" in data:
        kind = (
            "event"
            if "type" in data
            else "alignment"
            if "status" in data
            else "request"
        )
        checks[kind].validate(data)
    elif {"occurrence_id", "start", "end"} <= data.keys():
        checks["line"].validate(data)


def check(root):
    root = root.resolve()
    docs = [
        root / "README.md",
        root / "CHANGELOG.md",
        *sorted((root / "docs").glob("*.md")),
    ]
    checks = validators(root)
    signature = align_signature()
    totals = dict(markdown=len(docs), links=0, cli=0, python=0, json=0)
    errors = []
    for path in docs:
        try:
            text = path.read_text(encoding="utf-8")
            prose, blocks = markdown_parts(text)
            for target in LINK.findall(prose):
                target = target.removeprefix("<").removesuffix(">")
                url = urlsplit(target)
                if url.scheme or url.netloc:
                    continue
                destination = (
                    (path.parent / unquote(url.path)).resolve() if url.path else path
                )
                if not destination.exists():
                    raise ValueError(f"Missing local link: {target}")
                if url.fragment and destination.suffix == ".md":
                    if unquote(url.fragment) not in heading_ids(
                        destination.read_text()
                    ):
                        raise ValueError(f"Missing heading: {target}")
                totals["links"] += 1
            for language, code, line in blocks:
                try:
                    if language in ("bash", "sh", "shell"):
                        for arguments in cli_commands(code):
                            check_command(arguments, root)
                            totals["cli"] += 1
                    elif language == "python":
                        check_python(code, signature)
                        totals["python"] += 1
                    elif language == "json":
                        check_json(json.loads(code), checks)
                        totals["json"] += 1
                except Exception as exc:
                    raise ValueError(f"Example near line {line}: {exc}") from exc
            if path.name not in (
                "CHANGELOG.md",
                "MAINTENANCE_AUDIT.md",
            ) and not path.name.startswith("RELEASE_VALIDATION"):
                if re.search(r"/Users/[^/\s]+/|/Volumes/StudioVantablack/", text):
                    raise ValueError(
                        "Use portable example paths instead of private library paths"
                    )
        except Exception as exc:
            errors.append(f"{path.relative_to(root)}: {exc}")
    for path in sorted((root / "docs/protocol-v2").glob("*.example.json")):
        try:
            check_json(json.loads(path.read_text()), checks)
            totals["json"] += 1
        except Exception as exc:
            errors.append(f"{path.relative_to(root)}: {exc}")
    if errors:
        raise ValueError("\n".join(errors))
    print("Documentation OK: " + ", ".join(f"{n} {k}" for k, n in totals.items()))
    return totals


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = cli.parse_args()
    try:
        check(args.root)
    except (ValueError, ImportError) as exc:
        cli.exit(1, str(exc) + "\n")
