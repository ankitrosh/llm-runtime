"""One rank per worker. Rank zero serves HTTP and owns rendezvous."""

from dataclasses import dataclass
from typing import Protocol

import yaml

from . import defaults


def positive(n):
    return type(n) is int and n > 0


def identifier(value):
    if (
        not isinstance(value, str)
        or not value
        or value.startswith("-")
        or "\0" in value
        or any(c.isspace() for c in value)
        or ":" in value
    ):
        raise ValueError("expected model id or local POSIX path")
    return value


@dataclass(frozen=True)
class Config:
    model: str
    workers: int = defaults.WORKERS
    gpus: int = defaults.GPUS
    port: int = defaults.PORT
    master_port: int = defaults.MASTER_PORT

    def __post_init__(self):
        identifier(self.model)
        if (
            not all(
                map(positive, (self.workers, self.gpus, self.port, self.master_port))
            )
            or max(self.port, self.master_port) > 65535
            or self.port == self.master_port
        ):
            raise ValueError("expected positive counts and distinct valid ports")


def read(path):
    with open(path, encoding="utf8") as f:
        try:
            data = yaml.safe_load(f)
        except yaml.YAMLError:
            raise yaml.YAMLError("invalid or unsafe YAML") from None
    if not isinstance(data, dict):
        raise TypeError("expected configuration mapping")
    return Config(**data)


@dataclass(frozen=True)
class Plan:
    config: Config
    model: str
    ranks: tuple[int, ...]
    memory: float

    def __post_init__(self):
        identifier(self.model)
        if (
            not isinstance(self.ranks, tuple)
            or any(type(i) != int for i in self.ranks)
            or sorted(self.ranks) != list(range(self.config.workers))
        ):
            raise ValueError("ranks must cover each worker exactly once")
        if type(self.memory) not in (float, int) or not 0 < self.memory <= 1:
            raise ValueError("memory fraction outside (0,1]")


class Backend(Protocol):
    """Pure command for each rank. Deployment owns process and HTTP health checks."""

    image: str

    def command(self, plan: Plan, rank: int, master: str, bind: str) -> list[str]: ...
