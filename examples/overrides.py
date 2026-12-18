from llm_runtime import defaults as _defaults


def memory(config):
    return round(_defaults.memory(config) - 0.1, 2)
