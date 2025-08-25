"""
MindGames Environments

This module contains various multi-agent game environments including:
- Colonel Blotto game variants
- Other strategic games
"""

from .blotto import ColonelBlottoGymEnv
from .marl_blotto import SimultaneousBlottoEnv

# Create alias for consistent naming
ColonelBlottoMARLEnv = SimultaneousBlottoEnv

__all__ = [
    "ColonelBlottoGymEnv",
    "ColonelBlottoMARLEnv",
    "SimultaneousBlottoEnv",
]
