"""Namespace ownership (single writer per namespace). Must equal COMPONENT_REGISTRY.json (tests/test_contracts.py)."""

WRITERS = {
    "kernel": "KERNEL",
    "working": "WORKSPACE",
    "episodic": "LEARNING",
    "semantic": "LEARNING",
    "procedural": "LEARNING",
    "self_history": "SELF_MODEL",
    "self_model": "SELF_MODEL",
    "claims": "LANGUAGE",
}
NAMESPACES = tuple(WRITERS)
