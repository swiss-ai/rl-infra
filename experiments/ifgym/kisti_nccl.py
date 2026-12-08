"""HANGANG-only NCCL defaults for single-node Apertus 8B runs."""

from __future__ import annotations

from collections.abc import Mapping


def configure_single_node_nccl(plan: Mapping[str, object]) -> dict[str, str]:
    """Return NCCL overrides for one-node HANGANG Apertus 8B jobs.

    The container image sets ``NCCL_NET`` to its external libfabric network.
    A one-node HANGANG allocation has no Slingshot service, so NCCL cannot
    initialize that plugin. Explicitly select NCCL's built-in Socket network
    and disable external plugin loading. NCCL still uses its intra-node GPU
    transports, including NVLink.

    Keep this scoped to one-node HANGANG Apertus 8B runs. Multi-node HANGANG
    runs and other models retain their configured network.
    The returned mapping is intended to be applied to ``os.environ`` before
    Ray actors are created; NeMo-RL captures that environment in actor
    ``runtime_env`` dictionaries.
    """
    if (
        plan.get("site") != "hangang"
        or plan.get("model") != "apertus8b"
        or type(plan.get("nodes")) is not int
        or plan["nodes"] != 1
    ):
        return {}

    return {"NCCL_NET": "Socket", "NCCL_NET_PLUGIN": "none"}
