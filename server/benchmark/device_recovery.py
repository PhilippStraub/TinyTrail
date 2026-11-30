"""
In-process device health checks and power-cycle recovery for benchmark sweeps.

Replaces the old out-of-process supervisor (temp/run_supervised.py). The
pipeline calls into this module *between* experiments, when the per-run
PowerLogger has already released the DSP-3005 serial port, so recovery never
competes with power logging for the port.

Health check ("is the device ready for the next deploy?"):
  1. NATS request to time.sync.<device_id> -- answered by deployment-receiver.py,
     so a reply proves the Pi is up AND the receiver is connected to the broker.
  2. If that fails and device_host is set: ICMP ping, only to tell
     "Pi down / off the network" apart from "Pi up, receiver not responding"
     in the logs. Both lead to the same recovery.
  If the NATS broker itself cannot be reached, InfrastructureError is raised:
  power-cycling the Pi cannot fix a host-side broker.

Recovery:
  OUTP OFF -> wait -> OUTP ON -> poll the health check until the receiver
  answers again (boot_timeout_s) -> settle_s. Budgets (consecutive failed
  recoveries, total recoveries per sweep) stop the sweep with
  DeviceUnrecoverableError instead of power-cycling forever.

Configured via the "recovery" block in benchmark_config.json, see
RecoveryConfig for keys and defaults.
"""

import asyncio
import json
import platform
import subprocess
import time
from dataclasses import dataclass, field, fields
from typing import Any, Dict, Optional, Tuple

from benchmark_errors import ConfigError, DeviceUnrecoverableError, InfrastructureError
from run_logging import EventLog


@dataclass
class RecoveryConfig:
    enabled: bool = False
    # Optional hostname/IP for the diagnostic ping (e.g. "hans.local").
    device_host: Optional[str] = None
    # Power-cycle through the DSP-3005. Port defaults to power.port.
    power_cycle: bool = True
    power_port: Optional[str] = None
    # Health check before every deployment (baseline runs included).
    pre_deploy_check: bool = True
    receiver_timeout_s: float = 3.0
    health_retries: int = 3
    health_retry_delay_s: float = 5.0
    ping_timeout_ms: int = 2000
    # Power-cycle timing.
    power_off_wait_s: float = 30.0
    boot_timeout_s: float = 300.0
    boot_poll_interval_s: float = 10.0
    settle_s: float = 120.0  # post-boot timers inflate power right after a power-cycle (T2)
    # Budgets.
    max_retries_per_run: int = 2
    max_consecutive_failed_recoveries: int = 3
    max_total_recoveries: int = 30

    @classmethod
    def from_benchmark_config(cls, cfg: Dict) -> "RecoveryConfig":
        raw = dict(cfg.get("recovery") or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ConfigError(f"Unknown key(s) in 'recovery' config: {unknown}. Known: {sorted(known)}")
        rc = cls(**raw)
        if rc.power_port is None:
            rc.power_port = (cfg.get("power") or {}).get("port")
        if rc.enabled and rc.power_cycle and not rc.power_port:
            raise ConfigError("recovery.power_cycle=true needs recovery.power_port or power.port")
        return rc


def ping(host: str, timeout_ms: int = 2000) -> bool:
    """One ICMP echo, cross-platform. False on any failure."""
    if platform.system().lower() == "windows":
        cmd = ["ping", "-n", "1", "-w", str(int(timeout_ms)), host]
    else:
        cmd = ["ping", "-c", "1", "-W", str(max(1, int(round(timeout_ms / 1000)))), host]
    try:
        return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=timeout_ms / 1000 + 5).returncode == 0
    except Exception:
        return False


async def _receiver_responds_async(nats_url: str, device_id: str, timeout_s: float) -> bool:
    from nats.aio.client import Client as NATS

    nc = NATS()

    async def _quiet(_e):  # default error_cb logs a full traceback per attempt
        pass

    try:
        # max_reconnect_attempts must be > 0: nats-py's server selection treats
        # 0 as "unlimited" and retries the *initial* connect forever (found in T5).
        await asyncio.wait_for(
            nc.connect(nats_url, connect_timeout=5, allow_reconnect=False,
                       max_reconnect_attempts=1, error_cb=_quiet),
            timeout=15,
        )
    except Exception as e:
        raise InfrastructureError(f"NATS broker at {nats_url} unreachable: {e!r}") from e
    try:
        reply = await nc.request(f"time.sync.{device_id}", b"", timeout=timeout_s)
        json.loads(reply.data.decode())["pi_time"]
        return True
    except Exception:
        return False
    finally:
        try:
            await nc.close()
        except Exception:
            pass


def receiver_responds(nats_url: str, device_id: str, timeout_s: float = 3.0) -> bool:
    """True if deployment-receiver.py on the device answers its time.sync subject."""
    return asyncio.run(_receiver_responds_async(nats_url, device_id, timeout_s))


@dataclass
class DeviceRecovery:
    cfg: RecoveryConfig
    nats_url: str
    device_id: str
    events: EventLog = field(default_factory=EventLog)
    total_recoveries: int = 0

    @property
    def enabled(self) -> bool:
        return self.cfg.enabled

    # -- health ---------------------------------------------------------------

    def check_once(self) -> Tuple[bool, Dict[str, Any]]:
        details: Dict[str, Any] = {}
        ok = receiver_responds(self.nats_url, self.device_id, self.cfg.receiver_timeout_s)
        details["receiver"] = ok
        if not ok and self.cfg.device_host:
            details["ping"] = ping(self.cfg.device_host, self.cfg.ping_timeout_ms)
        return ok, details

    def is_healthy(self) -> Tuple[bool, Dict[str, Any]]:
        details: Dict[str, Any] = {}
        for attempt in range(max(1, self.cfg.health_retries)):
            ok, details = self.check_once()
            if ok:
                return True, details
            if attempt + 1 < self.cfg.health_retries:
                time.sleep(self.cfg.health_retry_delay_s)
        return False, details

    def ensure_healthy(self, run_id: str) -> bool:
        """Pre-deploy gate: recover first if the device is not ready.
        Returns True if a recovery was performed."""
        ok, details = self.is_healthy()
        if ok:
            return False
        self.events.emit("health_check_failed", run=run_id, **details)
        self.recover(reason="health_check_failed", run_id=run_id)
        return True

    # -- recovery -------------------------------------------------------------

    def _wait_until_healthy(self, deadline: float) -> bool:
        while time.time() < deadline:
            ok, _ = self.check_once()
            if ok:
                return True
            time.sleep(self.cfg.boot_poll_interval_s)
        return False

    def _power_cycle_once(self, run_id: str) -> bool:
        from dsp3005_reader import set_output

        port = self.cfg.power_port
        try:
            set_output(port, False)
            self.events.emit("power_off", run=run_id, port=port)
        except Exception as e:
            self.events.emit("power_command_failed", run=run_id, command="OUTP OFF", error=str(e))
            return False
        time.sleep(self.cfg.power_off_wait_s)
        try:
            set_output(port, True)
            self.events.emit("power_on", run=run_id, port=port)
        except Exception as e:
            self.events.emit("power_command_failed", run=run_id, command="OUTP ON", error=str(e))
            return False
        return self._wait_until_healthy(time.time() + self.cfg.boot_timeout_s)

    def recover(self, reason: str, run_id: str) -> None:
        """Bring the device back or raise DeviceUnrecoverableError."""
        if not self.cfg.enabled:
            raise DeviceUnrecoverableError(f"{reason} for {run_id} and recovery is disabled")

        self.total_recoveries += 1
        if self.total_recoveries > self.cfg.max_total_recoveries:
            self.events.emit("recovery_budget_exhausted", run=run_id,
                             total_recoveries=self.total_recoveries - 1)
            raise DeviceUnrecoverableError(
                f"Recovery budget exhausted ({self.cfg.max_total_recoveries} per sweep)")

        self.events.emit("recovery_start", run=run_id, reason=reason,
                         recovery_no=self.total_recoveries, power_cycle=self.cfg.power_cycle)
        started = time.time()
        for attempt in range(1, self.cfg.max_consecutive_failed_recoveries + 1):
            if self.cfg.power_cycle:
                ok = self._power_cycle_once(run_id)
            else:
                # No power control: just wait for the device to come back by itself.
                ok = self._wait_until_healthy(time.time() + self.cfg.boot_timeout_s)
            if ok:
                time.sleep(self.cfg.settle_s)
                self.events.emit("recovery_ok", run=run_id, attempt=attempt,
                                 duration_s=round(time.time() - started, 1))
                return
            self.events.emit("recovery_attempt_failed", run=run_id, attempt=attempt,
                             max_attempts=self.cfg.max_consecutive_failed_recoveries)
        self.events.emit("recovery_failed", run=run_id,
                         duration_s=round(time.time() - started, 1))
        raise DeviceUnrecoverableError(
            f"Device {self.device_id} not reachable after "
            f"{self.cfg.max_consecutive_failed_recoveries} recovery attempt(s) - "
            "possible hardware problem, needs manual attention")
