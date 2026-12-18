from dataclasses import dataclass

from . import defaults
from .contracts import Backend, Plan


@dataclass
class Runtime:
    plan: Plan
    backend: Backend

    def commands(self, master="127.0.0.1", bind="127.0.0.1"):
        result = {}
        for rank in self.plan.ranks:
            args = self.backend.command(self.plan, rank, master, bind)
            if (
                not isinstance(args, list)
                or not args
                or not all(isinstance(a, str) and a and "\0" not in a for a in args)
            ):
                raise ValueError(f"invalid argv for rank {rank}")
            result[rank] = list(args)
        return result

    def run(self, deployment, timeout=defaults.STARTUP_TIMEOUT):
        """Foreground ownership. stop must tolerate partial start and repeated calls."""
        failure = None
        try:
            deployment.start(self)
            deployment.wait_ready(timeout)
            deployment.monitor()
        except BaseException as exc:
            failure = exc
            raise
        finally:
            try:
                deployment.stop()
            except Exception as cleanup:
                prefix = (
                    f"Deployment failed: {failure}. " if failure is not None else ""
                )
                raise RuntimeError(f"{prefix}Cleanup failed: {cleanup}") from cleanup


def check(runtime):
    """Reusable offline checks. Also assert domain-specific results in caller tests."""
    if not isinstance(runtime.backend.image, str) or not runtime.backend.image.strip():
        raise ValueError("expected worker image")
    commands = runtime.commands()
    if commands != runtime.commands():
        raise ValueError("command generation must be deterministic")
    return commands
