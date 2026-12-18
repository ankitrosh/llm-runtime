"""Hooks consume immutable Config. Return model id, rank tuple or memory fraction."""


def model(config):
    return config.model


def ranks(config):
    return tuple(range(config.workers))


def memory(config):
    return 0.9
