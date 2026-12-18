import argparse
import json

import yaml

from . import build, read
from .deploy import Kubernetes, Local, render
from .factory import load
from .runtime import check


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "test", "render", "deploy"])
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--overrides")
    parser.add_argument("--context")
    parser.add_argument("--namespace")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--target", choices=["local", "kubernetes"], default="local")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    try:
        runtime = build(read(args.config), **load(args.overrides))
        commands = check(runtime)
        if args.action == "test":
            print("contracts passed")
        elif args.action == "plan":
            print(json.dumps(commands, indent=2))
        elif args.action == "render":
            print(yaml.safe_dump_all(render(runtime), sort_keys=False))
        else:
            if not args.live or args.timeout <= 0:
                parser.error("deploy requires --live and positive timeout")
            adapter = (
                Local()
                if args.target == "local"
                else Kubernetes(args.context, args.namespace)
            )
            runtime.run(adapter, args.timeout)
    except KeyboardInterrupt:
        return
    except Exception as e:  # noqa: BLE001 - translate trusted hook failures at CLI boundary
        parser.error(str(e))


if __name__ == "__main__":
    main()
