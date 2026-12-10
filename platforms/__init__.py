"""Platform backends for KDA-Pilot tasks.

Only the backends a task actually targets are implemented. There is no plugin
registry: the first MetaX task needs environment preparation and device
probing, so that is what exists.
"""

from __future__ import annotations


def get_backend(name: str):
    if name == "metax":
        from . import metax

        return metax
    raise ValueError(f"unknown platform backend: {name!r} (available: metax)")


__all__ = ["get_backend"]