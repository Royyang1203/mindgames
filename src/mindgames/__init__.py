"""
MindGames Package

A collection of multi-agent environments and reinforcement learning utilities
for strategic games and communication games.
"""

__version__ = "0.1.0"

# Import key components for easy access
from .envs import ColonelBlottoGymEnv, ColonelBlottoMARLEnv, SimultaneousBlottoEnv

__all__ = [
    "ColonelBlottoGymEnv",
    "ColonelBlottoMARLEnv",
    "SimultaneousBlottoEnv",
]
