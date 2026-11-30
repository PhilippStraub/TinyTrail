"""
Run-level logging for unattended benchmark sweeps.

setup_run_logging(log_dir) mirrors everything the pipeline prints (stdout and
stderr, including streamed subprocess output, see benchmark_pipeline.run_subprocess)
into <log_dir>/pipeline.log, each line prefixed with a local ISO timestamp,
while the console keeps the unprefixed output.

EventLog appends one JSON object per line to <log_dir>/events.jsonl for the
events that matter when reviewing a multi-day sweep afterwards: sweep start/end,
health checks that failed, result timeouts, power cycles, retries, aborts.

Both files are opened in append mode, so restarts by run_benchmark.py that
pass the same --log-dir keep one continuous log per session.
"""

import json
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, TextIO

_lock = threading.RLock()


def _now() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


class _TeeStream:
    """File-like object writing to the original stream and a shared log file."""

    def __init__(self, original: TextIO, log_file: TextIO):
        self._original = original
        self._log_file = log_file
        self._at_line_start = True

    def write(self, text: str) -> int:
        if not text:
            return 0
        with _lock:
            try:
                self._original.write(text)
            except UnicodeEncodeError:
                enc = getattr(self._original, "encoding", None) or "ascii"
                self._original.write(text.encode(enc, errors="replace").decode(enc))
            out = []
            for chunk in text.splitlines(keepends=True):
                if self._at_line_start:
                    out.append(f"[{_now()}] ")
                out.append(chunk)
                self._at_line_start = chunk.endswith("\n")
            self._log_file.write("".join(out))
            if "\n" in text:
                self._original.flush()
                self._log_file.flush()
        return len(text)

    def flush(self) -> None:
        with _lock:
            self._original.flush()
            self._log_file.flush()

    def reconfigure(self, **kwargs) -> None:
        if hasattr(self._original, "reconfigure"):
            self._original.reconfigure(**kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)


class EventLog:
    """Structured JSONL event log. Without a path it only prints."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else None

    def emit(self, event: str, **fields: Any) -> None:
        record: Dict[str, Any] = {"ts": _now(), "event": event, **fields}
        details = " ".join(f"{k}={v}" for k, v in fields.items())
        print(f"[EVENT] {event} {details}".rstrip(), flush=True)
        if self.path is None:
            return
        with _lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")


_active_log_file: Optional[TextIO] = None


def setup_run_logging(log_dir: Path) -> EventLog:
    """Start mirroring stdout/stderr into log_dir/pipeline.log; return the EventLog."""
    global _active_log_file
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    if _active_log_file is None:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
        _active_log_file = open(log_dir / "pipeline.log", "a", encoding="utf-8")
        sys.stdout = _TeeStream(sys.stdout, _active_log_file)
        sys.stderr = _TeeStream(sys.stderr, _active_log_file)
    return EventLog(log_dir / "events.jsonl")


def default_log_dir(results_dir: Path) -> Path:
    return Path(results_dir) / "_logs" / datetime.now().strftime("%Y%m%d_%H%M%S")
