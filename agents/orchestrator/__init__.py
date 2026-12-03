"""
agents/orchestrator/__init__.py

Sub-package for the central multi-agent orchestrator.

Public API:
    MultiAgentOrchestrator
    OrchestratorResult
"""

from agents.orchestrator.orchestrator import (
    MultiAgentOrchestrator,
    OrchestratorResult,
)

__all__ = ["MultiAgentOrchestrator", "OrchestratorResult"]
