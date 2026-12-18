"""Editable framework defaults. Hooks consume immutable Config."""

WORKERS = 1
GPUS = 1
PORT = 8000
MASTER_PORT = 29500
STARTUP_TIMEOUT = 600


def model(config):
    return config.model


def ranks(config):
    return tuple(range(config.workers))


def memory(config):
    return 0.9
