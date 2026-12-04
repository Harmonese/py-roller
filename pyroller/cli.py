"""CLI entry point: human presentation and the unchanged Protocol v2 worker."""

from contextlib import redirect_stdout
import json
import signal
import sys
import threading

from . import __version__
from .cli_args import parser
from .cli_config import resolve_options
from .cli_output import (
    HumanOutput,
    Redactor,
    capture_libraries,
    show_error,
    show_result,
    write_report,
)
from .protocol import EventStream, error_code, load_request


def align(*args, **kwargs):
    from .engine import align as run_alignment

    return run_alignment(*args, **kwargs)


def _json(value, file=None):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), file=file, flush=True)


def llm_options(args):
    """Retained helper for callers constructing explicit EngineConfig options."""
    return {
        key: getattr(args, key)
        for key in (
            "alignment_backend",
            "llm_base_url",
            "llm_model",
            "llm_api_key_env",
            "llm_api_key_file",
            "llm_timeout",
        )
        if getattr(args, key, None) is not None
    }


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else list(argv)
    root = parser()
    if not arguments:
        root.print_help()
        return 2
    args = root.parse_args(arguments)
    if args.command == "run" and any(
        hasattr(args, key)
        for key in ("config", "no_config", "quiet", "verbose", "debug")
    ):
        root.error("run accepts only --request; put engine options in the request")
    if getattr(args, "no_config", False) and getattr(args, "config", None) is not None:
        root.error("--config and --no-config are mutually exclusive")
    if (
        sum(bool(getattr(args, key, False)) for key in ("quiet", "verbose", "debug"))
        > 1
    ):
        root.error("--quiet, --verbose and --debug are mutually exclusive")
    machine = args.command == "run" or getattr(args, "json_events", False)
    json_report = getattr(args, "json", False)
    stdout, stderr = sys.stdout, sys.stderr
    redact = Redactor()
    ui = HumanOutput(
        stderr,
        quiet=getattr(args, "quiet", False),
        verbose=getattr(args, "verbose", False) or getattr(args, "debug", False),
        redact=redact,
    )
    if machine or json_report:
        ui.tty = False
    started = terminal = False
    output = config = log = None

    def progress(event):
        nonlocal started, terminal
        started = True
        terminal = event["type"] in ("completed", "failed", "cancelled")
        if log is not None and event.get("output_ready"):
            log.activate()
        if machine:
            _json(event, stdout)
        else:
            ui(event)

    previous = None
    if threading.current_thread() is threading.main_thread():
        previous = signal.signal(
            signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt())
        )
    try:
        from . import cli_commands as commands

        if args.command == "config":
            report = commands.configure(args)
            if json_report:
                _json(report, stdout)
            elif isinstance(report, str):
                print(report, file=stdout)
            else:
                print(f"Settings file: {report['path']}", file=stdout)
                for key, value in report["values"].items():
                    print(
                        f"{key} = {redact(value)}  [{redact(report['sources'][key])}]",
                        file=stdout,
                    )
            return 0
        if args.command == "run":
            request = load_request(args.request)
            audio, lyrics, output, config, request_id = (
                request.audio,
                request.lyrics,
                request.output,
                request.config,
                request.request_id,
            )
            ui.redact = redact = Redactor(config)
        else:
            config, _ = resolve_options(args)
            ui.redact = redact = Redactor(config)
            if args.command in ("doctor", "models"):
                if not json_report:
                    ui.start()
                with redirect_stdout(stderr):
                    if args.command == "doctor":
                        report, config = commands.doctor_report(args, config)
                    else:
                        report = commands.model_operations(args, config, ui)
                ui.close()
                if json_report:
                    _json(report, stdout)
                elif args.command == "doctor":
                    commands.show_doctor(
                        HumanOutput(
                            stdout, quiet=ui.quiet, verbose=ui.verbose, redact=redact
                        ),
                        report,
                        config,
                    )
                else:
                    commands.show_models(
                        HumanOutput(
                            stdout, quiet=ui.quiet, verbose=ui.verbose, redact=redact
                        ),
                        report,
                    )
                return 0 if args.command == "models" or report["ready"] else 1
            audio, lyrics, output, display_config = commands.prepare_alignment(
                args, config
            )
            request_id = None
            if not machine:
                commands.task_banner(ui, audio, lyrics, output, display_config)
        if machine:
            with redirect_stdout(stderr):
                align(audio, lyrics, output, config, progress, request_id=request_id)
        else:
            ui.stage = "preflight"
            ui.render(force=True)
            ui.start()
            with capture_libraries(output, redact) as task_log:
                log = task_log
                try:
                    document = align(
                        audio, lyrics, output, config, progress, request_id=request_id
                    )
                except (Exception, KeyboardInterrupt):
                    import traceback

                    task_log.write(traceback.format_exc())
                    raise
            ui.close()
            if log.error is not None:
                ui.line(
                    f"Warning: runtime.log could not be saved completely: {log.error}",
                    always=True,
                )
            if document is not None:
                try:
                    write_report(output, document, ui.metrics, ui.stage_times, redact)
                except OSError as exc:
                    ui.line(
                        f"Warning: alignment completed, but report.txt could not be written: {exc}",
                        always=True,
                    )
                show_result(ui, output, document)
            print(output / "result.lrc", file=stdout)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        ui.close()
        cancelled = isinstance(exc, KeyboardInterrupt)
        if machine and not terminal:
            if not started:
                stream = EventStream(sink=progress)
                stream.emit(dict(type="started"))
                stream.emit(
                    dict(
                        type="cancelled" if cancelled else "failed",
                        code="cancelled" if cancelled else error_code(exc),
                        message=redact(str(exc)) or "Cancelled",
                    )
                )
        elif json_report:
            _json(
                dict(
                    protocol_version=2,
                    engine="py-roller",
                    engine_version=__version__,
                    type=args.command,
                    ready=False,
                    code=error_code(exc),
                    message=redact(str(exc)),
                ),
                stdout,
            )
        show_error(ui, exc, output=output, debug=getattr(args, "debug", False))
        return 130 if cancelled else 1
    finally:
        ui.close()
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
