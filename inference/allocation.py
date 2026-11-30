"""Compatibility import for capacity providers."""

from .infrastructure import KubernetesAllocation, LocalAllocation

__all__ = ["KubernetesAllocation", "LocalAllocation"]
