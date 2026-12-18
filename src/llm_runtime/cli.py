import argparse
import json
import signal

import yaml

from . import build, defaults, read
from .deploy import Kubernetes, Local, manifests, render
from .factory import load
from .runtime import check


def _terminate(signum, frame):
    # Unwind Runtime.run so both deployment adapters get to clean up.
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "test", "render", "deploy"])
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--overrides")
    parser.add_argument("--context")
    parser.add_argument("--namespace")
    parser.add_argument("--timeout", type=int, default=defaults.STARTUP_TIMEOUT)
    parser.add_argument("--target", choices=["local", "kubernetes"], default="local")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    try:
        overrides = load(args.overrides)
        renderer = overrides.pop("renderer", render)
        if not callable(renderer):
            raise TypeError("renderer must be callable")
        runtime = build(read(args.config), **overrides)
        commands = check(runtime)
        if args.action == "test":
            manifests(runtime, "llm", renderer)
            print("contracts passed")
        elif args.action == "plan":
            print(json.dumps(commands, indent=2))
        elif args.action == "render":
            print(
                yaml.safe_dump_all(manifests(runtime, "llm", renderer), sort_keys=False)
            )
        else:
            if not args.live or args.timeout <= 0:
                parser.error("deploy requires --live and positive timeout")
            if args.target == "local" and renderer is not render:
                parser.error("a renderer requires --target kubernetes")
            adapter = (
                Local()
                if args.target == "local"
                else Kubernetes(args.context, args.namespace, renderer=renderer)
            )
            previous = signal.signal(signal.SIGTERM, _terminate)
            try:
                runtime.run(adapter, args.timeout)
            except Exception as exc:
                if exc.__context__ is not None and not exc.__suppress_context__:
                    parser.error(f"{exc.__context__} Cleanup failed: {exc}")
                raise
            finally:
                signal.signal(signal.SIGTERM, previous)
    except KeyboardInterrupt:
        return
    except Exception as e:  # noqa: BLE001 - translate trusted hook failures at CLI boundary
        parser.error(str(e))


if __name__ == "__main__":
    main()
