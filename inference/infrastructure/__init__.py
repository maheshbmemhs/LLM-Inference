"""Replica capacity providers."""

from .allocation import KubernetesAllocation, LocalAllocation

__all__ = ["KubernetesAllocation", "LocalAllocation"]
