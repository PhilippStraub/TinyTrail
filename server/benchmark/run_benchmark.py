#!/usr/bin/env python3
"""
Restart wrapper for unattended, multi-day benchmark sweeps.

Device problems (Pi unreachable, result timeouts) are handled *inside*
benchmark_pipeline.py (health check, DSP-3005 power-cycle, retry, see
device_recovery.py). This wrapper only covers what the pipeline cannot handle
itself:

  - an unclassified crash (exit code 1)      -> restart
  - a hang (no output for stall_timeout_s)   -> kill, restart
  - every other exit code is a deliberate stop (config error, device
    unrecoverable, power logging failed, NATS down, Ctrl+C) and is passed
    through without restarting (see benchmark_errors.py)

Restarts resume via skip_completed. All restarts of one session share one log
folder: results/_logs/<timestamp>/ with
  supervisor.log   this wrapper's decisions (+ the child's last lines on failure)
  pipeline.log     full pipeline output across all restarts
  events.jsonl     structured events (timeouts, power-cycles, retries, aborts)

Usage (any extra arguments are passed to benchmark_pipeline.py):
  python run_benchmark.py
  python run_benchmark.py --config my_cfg.json --results-dir results_run2

Wrapper settings live in the optional "wrapper" block of the benchmark config:
  "wrapper": {"max_restarts": 5, "restart_delay_s": 60, "stall_timeout_s": null}
stall_timeout_s=null derives a safe value from result_timeout_seconds and the
recovery timings.
"""

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, List, Tuple

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))

from benchmark_errors import (  # noqa: E402
    EXIT_CODE_NAMES,
    EXIT_CONFIG,
    EXIT_INTERRUPTED,
    EXIT_OK,
    RESTARTABLE_EXIT_CODES,
)
from benchmark_pipeline import DEFAULT_CONFIG, DEFAULT_RESULTS_DIR, load_benchmark_config  # noqa: E402
from device_recovery import RecoveryConfig  # noqa: E402

PIPELINE_SCRIPT = BENCH_DIR / "benchmark_pipeline.py"
IS_WINDOWS = os.name == "nt"
TERMINATE_GRACE_S = 30
TAIL_LINES = 200
EXIT_STALLED = -1  # internal marker, never returned to the shell


class Supervisor:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self._lock = threading.Lock()

    def log(self, msg: str) -> None:
        line = f"[{datetime.now().isoformat(timespec='seconds')}] [WRAPPER] {msg}"
        with self._lock:
            print(line, flush=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def log_block(self, title: str, lines: List[str]) -> None:
        with self._lock, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"----- {title} -----\n")
            f.writelines(lines)
            f.write("----- end -----\n")


def _wrapper_settings(cfg: Dict) -> Dict:
    raw = dict(cfg.get("wrapper") or {})
    settings = {
        "max_restarts": int(raw.get("max_restarts", 5)),
        "restart_delay_s": float(raw.get("restart_delay_s", 60)),
        "stall_timeout_s": raw.get("stall_timeout_s"),
    }
    if settings["stall_timeout_s"] is None:
        # Longest legitimately silent stretch: waiting for one result, or one
        # full recovery attempt (power off + boot wait + settle). Plus margin.
        rc = RecoveryConfig.from_benchmark_config(cfg)
        quiet = max(
            float(cfg.get("result_timeout_seconds", 1800)),
            rc.power_off_wait_s + rc.boot_timeout_s + rc.settle_s,
        )
        settings["stall_timeout_s"] = quiet + 900
    settings["stall_timeout_s"] = float(settings["stall_timeout_s"])
    return settings


def _terminate(proc: subprocess.Popen, sup: Supervisor) -> None:
    """Soft interrupt first (pipeline cleans up and frees the COM port), hard kill after a grace period."""
    try:
        if IS_WINDOWS:
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(proc.pid, signal.SIGINT)
    except Exception as e:
        sup.log(f"Soft interrupt failed ({e}); terminating")
        proc.terminate()
    try:
        proc.wait(timeout=TERMINATE_GRACE_S)
        return
    except subprocess.TimeoutExpired:
        sup.log(f"Pipeline still alive after {TERMINATE_GRACE_S}s -> kill")
    proc.kill()
    proc.wait(timeout=15)


def run_once(cmd: List[str], stall_timeout_s: float, sup: Supervisor) -> Tuple[int, Deque[str], float]:
    """Run the pipeline once. Returns (exit_code | EXIT_STALLED | EXIT_INTERRUPTED, tail, elapsed_s)."""
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    popen_kwargs = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if IS_WINDOWS \
        else {"start_new_session": True}
    started = time.time()
    proc = subprocess.Popen(
        cmd, cwd=str(BENCH_DIR), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
        **popen_kwargs,
    )
    tail: Deque[str] = deque(maxlen=TAIL_LINES)
    last_output = [time.time()]

    def pump() -> None:
        # Must never die: if nobody drains the pipe, the pipeline blocks on its
        # next print once the OS pipe buffer is full (looks like a hang).
        assert proc.stdout is not None
        for line in proc.stdout:
            last_output[0] = time.time()
            tail.append(line)
            try:
                sys.stdout.write(line)
                sys.stdout.flush()
            except Exception:
                pass
        proc.stdout.close()

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    try:
        while True:
            # poll() + sleep() instead of proc.wait(timeout): on Windows a Ctrl+C
            # does not reliably interrupt a main thread blocked in Popen.wait()
            # (T7 saw a 2.5 min delay), whereas time.sleep() is interruptible.
            rc = proc.poll()
            if rc is not None:
                reader.join(timeout=10)
                return rc, tail, time.time() - started
            time.sleep(1)
            silent_s = time.time() - last_output[0]
            if silent_s > stall_timeout_s:
                sup.log(f"No pipeline output for {silent_s:.0f}s (> {stall_timeout_s:.0f}s) -> "
                        "treating as hung, stopping it")
                _terminate(proc, sup)
                reader.join(timeout=10)
                return EXIT_STALLED, tail, time.time() - started
    except KeyboardInterrupt:
        sup.log("Ctrl+C -> stopping pipeline")
        _terminate(proc, sup)
        reader.join(timeout=10)
        return EXIT_INTERRUPTED, tail, time.time() - started


def main() -> int:
    # The child prints UTF-8 (arrows etc.); a redirected Windows console defaults
    # to cp1252 and would raise UnicodeEncodeError on echo.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = argparse.ArgumentParser(
        description="Restart wrapper around benchmark_pipeline.py (extra args are passed through).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--log-dir", type=Path, default=None)
    args, passthrough = parser.parse_known_args()
    if any(a in ("--dry-run", "--rebuild-summary") for a in passthrough):
        print("[WRAPPER] --dry-run/--rebuild-summary need no wrapper; run benchmark_pipeline.py directly.")
        return EXIT_CONFIG

    results_dir = args.results_dir.resolve()
    log_dir = (args.log_dir or results_dir / "_logs" / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    sup = Supervisor(log_dir / "supervisor.log")

    try:
        cfg = load_benchmark_config(args.config)
        settings = _wrapper_settings(cfg)
    except Exception as e:
        sup.log(f"Cannot read config {args.config}: {e}")
        return EXIT_CONFIG

    cmd = [sys.executable, str(PIPELINE_SCRIPT),
           "--config", str(args.config.resolve()),
           "--results-dir", str(results_dir),
           "--log-dir", str(log_dir), *passthrough]
    sup.log("=" * 60)
    sup.log(f"Session start. Logs: {log_dir}")
    sup.log(f"Command: {' '.join(cmd)}")
    sup.log(f"max_restarts={settings['max_restarts']}  restart_delay_s={settings['restart_delay_s']:.0f}  "
            f"stall_timeout_s={settings['stall_timeout_s']:.0f}")

    restarts = 0
    while True:
        rc, tail, elapsed = run_once(cmd, settings["stall_timeout_s"], sup)

        if rc == EXIT_OK:
            sup.log(f"Pipeline finished (exit 0) after {elapsed / 3600:.2f} h. Session complete.")
            return EXIT_OK
        if rc == EXIT_INTERRUPTED:
            sup.log("Stopped by user.")
            return EXIT_INTERRUPTED

        label = "stalled" if rc == EXIT_STALLED else f"exit {rc} ({EXIT_CODE_NAMES.get(rc, 'unknown')})"
        sup.log(f"Pipeline ended: {label} after {elapsed / 60:.1f} min")
        sup.log_block(f"last {len(tail)} lines of pipeline output", list(tail))

        if rc != EXIT_STALLED and rc not in RESTARTABLE_EXIT_CODES:
            sup.log("ALERT: not restartable (see exit code) -> needs manual attention. Session stopped.")
            return rc
        if restarts >= settings["max_restarts"]:
            sup.log(f"ALERT: restart budget ({settings['max_restarts']}) exhausted. Session stopped.")
            return rc if rc != EXIT_STALLED else 1

        restarts += 1
        sup.log(f"Restart {restarts}/{settings['max_restarts']} in {settings['restart_delay_s']:.0f}s "
                "(skip_completed resumes finished runs)")
        try:
            time.sleep(settings["restart_delay_s"])
        except KeyboardInterrupt:
            sup.log("Stopped by user during restart delay.")
            return EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
