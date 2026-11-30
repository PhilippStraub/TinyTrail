"""
Shared exception types and process exit codes for the benchmark pipeline.

benchmark_pipeline.py maps every abort to one of these exit codes, and
run_benchmark.py (the outer wrapper) uses them to decide whether a restart can
help. Only EXIT_UNEXPECTED (an unclassified crash) and a stalled pipeline are
restarted; every other code is a deliberate stop that needs a human.
"""

EXIT_OK = 0                    # sweep finished
EXIT_UNEXPECTED = 1            # unclassified crash -> wrapper may restart
EXIT_CONFIG = 2                # bad config / missing file -> fix and rerun
EXIT_DEVICE_UNRECOVERABLE = 3  # device stayed unreachable / timed out after all recoveries
EXIT_POWER_LOGGING = 4         # required power logging failed
EXIT_INFRASTRUCTURE = 5        # NATS broker or other host-side service unreachable
EXIT_INTERRUPTED = 130         # Ctrl+C

EXIT_CODE_NAMES = {
    EXIT_OK: "ok",
    EXIT_UNEXPECTED: "unexpected_error",
    EXIT_CONFIG: "config_error",
    EXIT_DEVICE_UNRECOVERABLE: "device_unrecoverable",
    EXIT_POWER_LOGGING: "power_logging_error",
    EXIT_INFRASTRUCTURE: "infrastructure_error",
    EXIT_INTERRUPTED: "interrupted",
}

# Exit codes after which the wrapper restarts the pipeline (skip_completed
# carries finished experiments forward).
RESTARTABLE_EXIT_CODES = {EXIT_UNEXPECTED}


class BenchmarkError(Exception):
    exit_code = EXIT_UNEXPECTED


class ConfigError(BenchmarkError):
    exit_code = EXIT_CONFIG


class DeviceUnrecoverableError(BenchmarkError):
    exit_code = EXIT_DEVICE_UNRECOVERABLE


class PowerLoggingError(BenchmarkError):
    exit_code = EXIT_POWER_LOGGING


class InfrastructureError(BenchmarkError):
    exit_code = EXIT_INFRASTRUCTURE
