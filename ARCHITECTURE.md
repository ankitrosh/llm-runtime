# Audit

Read-only review of [V1](https://github.com/ankitrosh/llm-eks-v1/tree/1b9a39969e74cfef5a97d7f081550c3d9fffa371) on Windows. extensions/registry.py and contracts.py resolve named specs through a shared context. Keep explicit failures and replace registration with keyword arguments. vllm_policy.py edits deployment choices while backends/vllm/launcher.py builds argv. Build argv once for both targets. Retain lifecycle checks from backends/external_adapter.py and let clients call the provider HTTP API directly.

The freeze and benchmark documents describe historical GPU evidence. Scheduler invocation says nothing about speed. This repository requires its own measurements and makes no native attention or cache replacement guarantee.
