"""XAIP's public, deterministic cognitive engine API."""
from .cognition.agent import XAIP
from .kernel.kernel import Kernel

__all__ = ["XAIP", "Kernel"]
__version__ = "24.0.1"
