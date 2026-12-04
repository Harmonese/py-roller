"""Human presentation of public events and results, independent of alignment."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import errno
import io
import os
import re
import threading
import time
import traceback


STAGES = {
    "preflight": "Checking inputs and setup",
    "separation": "Separating vocals",
    "decode": "Reading audio",
    "models": "Preparing models",
    "ctc": "Analyzing sounds",
    "whisper": "Recognizing lyrics",
    "llm": "Matching lyrics with the remote model",
    "alignment": "Matching and timing lyrics",
    "save": "Saving results",
}


def clock(seconds):
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    return f"{minutes:02d}:{seconds:02d}"


class Redactor:
    def __init__(self, config=None):
        self.secrets = set()
        names = {"PYROLLER_LLM_API_KEY"}
        if config is not None:
            names.add(config.llm_api_key_env)
            if config.llm_api_key_file is not None:
                try:
                    self.secrets.add(
                        config.llm_api_key_file.read_text(encoding="utf-8-sig").strip()
                    )
                except (OSError, UnicodeError):
                    pass
        self.secrets.update(os.environ.get(name, "") for name in names)
        self.secrets.discard("")

    def __call__(self, value):
        text = str(value)
        for secret in sorted(self.secrets, key=len, reverse=True):
            text = text.replace(secret, "[REDACTED]")
        text = re.sub(
            r"(?i)(authorization\s*[:=]\s*(?:bearer\s+)?)[^\s'\"]+",
            r"\1[REDACTED]",
            text,
        )
        # A provider's error may contain terminal escapes or an authenticated proxy.
        text = re.sub(r"(https?://)[^/\s@]+@", r"\1[REDACTED]@", text)
        return "".join(
            c if c in "\n\t" or ord(c) >= 32 and ord(c) != 127 else "?" for c in text
        )


class TaskLog(io.TextIOBase):
    """Capture Python/library chatter after runtime has created its job directory."""

    def __init__(self, output, redact):
        self.output, self.redact = output, redact
        self.pending = ""
        self.early = ""
        self.file = None
        self.active = False
        self.error = None
        self.lock = threading.RLock()

    def activate(self):
        """Only called after the engine confirms ownership of a new directory."""
        with self.lock:
            self.active = True
            self._write("")

    def writable(self):
        return True

    def write(self, value):
        with self.lock:
            self.pending += str(value)
            while "\n" in self.pending:
                line, self.pending = self.pending.split("\n", 1)
                self._write(self.redact(line) + "\n")
            # Avoid unbounded third-party progress lines without splitting secrets.
            if len(self.pending) > 65536:
                self.pending = "[oversized log line omitted]\n"
        return len(value)

    def _write(self, text):
        if self.error is not None:
            return
        try:
            if self.file is None and self.active:
                self.file = (self.output / "runtime.log").open("x", encoding="utf-8")
                self.file.write(self.early)
                self.early = ""
            if self.file is not None:
                self.file.write(text)
                self.file.flush()
            else:
                self.early = (self.early + text)[-65536:]
        except OSError as exc:
            self.error = exc

    def flush(self):
        with self.lock:
            if self.file is not None:
                try:
                    self.file.flush()
                except OSError as exc:
                    self.error = exc

    def finish(self):
        with self.lock:
            if self.pending:
                self._write(self.redact(self.pending))
                self.pending = ""
            self._write("")
            if self.file is not None:
                try:
                    self.file.close()
                except OSError as exc:
                    self.error = exc
                self.file = None


@contextmanager
def capture_libraries(output, redact):
    log = TaskLog(output, redact)
    try:
        with redirect_stdout(log), redirect_stderr(log):
            yield log
    finally:
        log.finish()


class HumanOutput:
    def __init__(self, stream, *, quiet=False, verbose=False, redact=None):
        self.stream, self.quiet, self.verbose = stream, quiet, verbose
        self.redact = redact or Redactor()
        self.tty = bool(getattr(stream, "isatty", lambda: False)())
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.thread = None
        self.stage = None
        self.stage_started = self.last_render = time.monotonic()
        self.detail = ""
        self.dynamic = False
        self.started = False
        self.terminal = False
        self.metrics = {}
        self.result = None
        self.stage_times = {}

    def line(self, value, *, always=False):
        if self.quiet and not always:
            return
        with self.lock:
            self._clear()
            print(self.redact(value), file=self.stream, flush=True)

    def _clear(self):
        if self.dynamic:
            self.stream.write("\r\033[2K")
            self.dynamic = False

    def start(self):
        if self.quiet:
            return
        self.thread = threading.Thread(
            target=self._heartbeat, name="pyroller-terminal", daemon=True
        )
        self.thread.start()

    def _heartbeat(self):
        while not self.stop.wait(1):
            self.render(heartbeat=True)

    def render(self, *, heartbeat=False, force=False):
        if self.quiet or self.stage is None or self.stop.is_set():
            return
        with self.lock:
            now = time.monotonic()
            interval = 1 if self.tty else 15
            if not force and now - self.last_render < interval:
                return
            self.last_render = now
            elapsed = clock(now - self.stage_started)
            status = STAGES.get(self.stage, self.stage)
            if self.stage == "llm" and heartbeat and "reused cache" not in self.detail:
                status = "Waiting for the remote model"
            text = f"{status}{self.detail} | stage elapsed {elapsed}"
            self._clear()
            if self.tty:
                self.stream.write("\r" + self.redact(text))
                self.dynamic = True
                self.stream.flush()
            else:
                print(self.redact(text), file=self.stream, flush=True)

    def __call__(self, event):
        self.started = True
        kind = event["type"]
        if kind == "progress":
            stage = event["stage"]
            with self.lock:
                changed = stage != self.stage
                if changed:
                    self._end_stage()
                    self.stage, self.stage_started = stage, time.monotonic()
                self.detail = ""
                if "audio_available_until" in event and "duration" in event:
                    self.detail = f": {clock(event['audio_available_until'])} / {clock(event['duration'])} audio in this stage"
                if "cached" in event:
                    state = (
                        "reused cache"
                        if event["cached"]
                        else "API request"
                        if stage == "llm"
                        else "computing"
                        if stage == "separation"
                        else "computed"
                    )
                    self.detail += f" [{state}]"
                if event.get("operation"):
                    self.detail += (
                        f": {event['operation']} {event.get('model_kind', '')}"
                    )
                self.render(force=changed)
        elif kind == "snapshot":
            self.result = event
            if not event.get("final"):
                self.line(
                    f"Preview: {len(event['lines'])} located instances; still revisable."
                )
        elif kind in ("completed", "failed", "cancelled"):
            with self.lock:
                self._end_stage()
                self.stage = None
                self.terminal = True
                self.metrics = event.get("metrics", {})

    def _end_stage(self):
        if self.stage:
            # Fast cache replays can finish between terminal refreshes. Preserve
            # their last audio/cache update at the stage boundary as well.
            if self.detail:
                self.render(force=True)
            elapsed = time.monotonic() - self.stage_started
            self.stage_times[self.stage] = self.stage_times.get(self.stage, 0) + elapsed
            if self.verbose:
                self.line(f"{STAGES.get(self.stage, self.stage)}: {elapsed:.1f}s")
        self._clear()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        with self.lock:
            self._clear()


def result_lines(document, metrics=None):
    summary = document["summary"]
    ordered = document["alignment_mode"] == "ordered"
    result = ["Processing completed. Timings have not been manually verified."]
    if ordered:
        result.append(
            f"Input instances: {summary['input_lines']}; located: {summary['located_instances']}; unlocated: {summary['unlocated_input_lines']}."
        )
    else:
        result.append(
            f"Input lyric identities: {summary['input_lines']}; located performances: {summary['located_instances']}; unseen identities: {summary['unobserved_lines']}."
        )
        result.append(
            "Unordered input cannot reveal how many repeated performances are missing."
        )
    result.append(
        f"Timing: {summary['coarse_instances']} coarse; {summary['refined_instances']} CTC-refined; {summary['other_timing_instances']} other. Counts are not accuracy."
    )
    if not summary["located_instances"]:
        result.append(
            "WARNING: No lyrics were located. The LRC is empty; review the report."
        )
    elif summary["unlocated_input_lines"] or summary["coarse_instances"]:
        result.append("Review needed: some lyrics are unlocated or have coarse timing.")
    if summary.get("inferred_instances", 0):
        result.append(
            f"Context-only proposals: {summary['inferred_instances']}; excluded from LRC and not additional located instances."
        )
    metrics = metrics or {}
    if "total_seconds" in metrics:
        result.append(f"Total elapsed: {metrics['total_seconds']:.1f}s")
    return result


def missing_lines(document):
    return (
        document.get("unaligned_lines", [])
        if document["alignment_mode"] == "ordered"
        else document.get("unobserved_lines", [])
    )


def describe_missing(row):
    position = (
        f"line {row['input_line_index'] + 1}: " if "input_line_index" in row else ""
    )
    return f"{position}{row['text']} [{row.get('reason', 'not_located')}]"


def write_report(output, document, metrics, stage_times, redact):
    # Use a sibling temporary file and replace, just like configuration writes.
    import tempfile

    text = result_lines(document, metrics)
    text.extend(["", "Unlocated lyrics (reasons reported by the engine):"])
    text.extend(describe_missing(row) for row in missing_lines(document))
    if not missing_lines(document):
        text.append("None reported.")
    text.extend(["", "Coarse timing (review against audio):"])
    for row in document["lines"]:
        if row.get("timing_method") in ("whisper_matched_words", "llm_coarse"):
            text.append(
                f"{row['start']:.2f}s: {row['text']} [{row.get('timing_reason', row.get('timing_status', 'coarse'))}]"
            )
    text.extend(["", "Elapsed times reported by the engine (may overlap):"])
    text.extend(
        f"{name}: {value:.3f}s"
        for name, value in sorted(metrics.items())
        if name.endswith("_seconds")
    )
    text.extend(["", "Observed CLI stages (wall time):"])
    text.extend(f"{name}: {value:.3f}s" for name, value in stage_times.items())
    text.extend(
        [
            "",
            f"LRC: {output / 'result.lrc'}",
            f"Structured result: {output / 'alignment.json'}",
            f"Logs: {output / 'runtime.log'}",
        ]
    )
    fd, temp = tempfile.mkstemp(prefix=".report-", dir=output)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(redact("\n".join(text)) + "\n")
        os.replace(temp, output / "report.txt")
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def show_result(ui, output, document):
    for line in result_lines(document, ui.metrics):
        ui.line(line)
    missing = missing_lines(document)
    if ui.quiet and (
        missing or document["summary"]["coarse_instances"] or not document["lines"]
    ):
        ui.line(
            f"Review needed: unlocated lyrics, coarse timing or an empty result; see {output / 'report.txt'}.",
            always=True,
        )
    for row in missing[:5]:
        ui.line("  " + describe_missing(row))
    if len(missing) > 5:
        ui.line(f"  ... and {len(missing) - 5} more in report.txt")
    ui.line(f"LRC: {output / 'result.lrc'}\nReview report: {output / 'report.txt'}")
    if ui.verbose:
        for name, value in sorted(ui.metrics.items()):
            if name.endswith("_seconds") or name.endswith("_cache_hits"):
                ui.line(f"{name}: {value}")


def show_error(ui, exc, *, output=None, debug=False):
    if isinstance(exc, KeyboardInterrupt):
        message = "Cancelled. Completed evidence windows remain cached; start a new job to reuse them."
        hint = None
    else:
        message = str(exc) or type(exc).__name__
        hint = getattr(exc, "hint", None)
        if hint is None:
            if isinstance(exc, FileExistsError):
                hint = "Choose a new output directory, or omit -o for an automatic task directory."
            elif isinstance(exc, UnicodeError):
                hint = "Save the lyrics file as UTF-8 and try again."
            elif isinstance(exc, FileNotFoundError):
                hint = "Check the input paths. Use 'py-roller doctor' to check dependencies and models."
            elif isinstance(exc, PermissionError):
                hint = "Choose a writable output/cache directory and check file permissions."
            elif isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT):
                hint = "Free disk space or choose another output/cache directory."
            elif isinstance(exc, ImportError):
                hint = "Run 'py-roller doctor' to identify the missing dependency."
            else:
                hint = "Use --debug for exception details; check the task log if one was created."
    ui.line(f"py-roller: {message}", always=True)
    if hint:
        ui.line("Next: " + hint, always=True)
    if output is not None and output.is_dir():
        existing = [
            name
            for name in (
                "preview.lrc",
                "result.lrc",
                "alignment.json",
                "run.json",
                "events.jsonl",
                "runtime.log",
                "llm/error.json",
            )
            if (output / name).is_file()
        ]
        ui.line(
            f"Task directory: {output}\nExisting artifacts: {', '.join(existing) or 'none'}",
            always=True,
        )
    if debug:
        ui.line(
            "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
            always=True,
        )
