"""
Multi-Agent Colonel Blotto Environment for MARL

This module implements a simultaneous-action multi-agent environment for the Colonel Blotto game,
where multiple RL agents act simultaneously in each step.
"""

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class SimultaneousBlottoEnv(gym.Env):
    """
    Multi-Agent Colonel Blotto environment with simultaneous actions.

    In this environment, both players act simultaneously in each step, which is more
    natural for the Colonel Blotto game mechanics and suitable for MARL algorithms.

    Args:
        num_fields (int): Number of fields to allocate units to (default: 3)
        num_total_units (int): Total units each player can allocate per round (default: 20)
        num_rounds (int): Maximum number of rounds in a game (default: 10)
        render_mode (str): Rendering mode - 'human', 'ansi', or None (default: None)
    """

    metadata = {"render_modes": ["human", "ansi"], "render_fps": 4}

    def __init__(
        self,
        num_fields: int = 3,
        num_total_units: int = 20,
        num_rounds: int = 10,
        render_mode: Optional[str] = None,
    ):
        super().__init__()

        # Game parameters
        self.num_fields = max(2, min(num_fields, 10))
        self.num_total_units = max(num_total_units, self.num_fields)
        self.num_rounds = num_rounds
        self.render_mode = render_mode

        # Player identifiers
        self.agents = ["player_0", "player_1"]
        self.num_agents = len(self.agents)

        # Action space: allocation of units to each field (same for both players)
        self.action_space = spaces.MultiDiscrete(
            [self.num_total_units + 1] * self.num_fields
        )

        # Observation space: [current_round, own_score, opponent_score, opponent_last_allocation (num_fields)]
        obs_size = 3 + self.num_fields  # No player indicator needed in MARL
        self.observation_space = spaces.Box(
            low=0,
            high=max(self.num_rounds, self.num_total_units),
            shape=(obs_size,),
            dtype=np.float32,
        )

        # Initialize game state
        self.reset()

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Reset the environment and return initial observations for both players."""
        super().reset(seed=seed)

        # Initialize game state
        self.current_round = 1
        self.scores = {"player_0": 0, "player_1": 0}
        self.last_allocations = {
            "player_0": np.zeros(self.num_fields, dtype=np.int32),
            "player_1": np.zeros(self.num_fields, dtype=np.int32),
        }
        self.game_over = False
        self.winner = None

        # Game history for analysis
        self.round_history = []

        # Get initial observations
        observations = self._get_observations()
        info = self._get_info()

        return observations, info

    def step(
        self, actions: Dict[str, np.ndarray]
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Any],
    ]:
        """
        Execute one step with simultaneous actions from both players.

        Args:
            actions: Dictionary with keys "player_0" and "player_1", values are allocation arrays

        Returns:
            observations: Dictionary of observations for each player
            rewards: Dictionary of rewards for each player
            terminated: Dictionary of termination flags for each player
            truncated: Dictionary of truncation flags for each player
            info: Dictionary of additional information
        """
        if self.game_over:
            raise RuntimeError("Game is over. Please reset the environment.")

        # Validate and process actions
        processed_actions = {}
        for agent in self.agents:
            if agent not in actions:
                raise ValueError(f"Missing action for {agent}")
            processed_actions[agent] = self._process_action(actions[agent])

        # Resolve battle between both players
        rewards = self._resolve_battle(
            processed_actions["player_0"], processed_actions["player_1"]
        )

        # Update game state
        self.current_round += 1
        self.last_allocations = processed_actions.copy()

        # Store round history
        self.round_history.append(
            {
                "round": self.current_round - 1,
                "player_0_allocation": processed_actions["player_0"].copy(),
                "player_1_allocation": processed_actions["player_1"].copy(),
                "player_0_wins": self._count_field_wins(
                    processed_actions["player_0"], processed_actions["player_1"]
                )[0],
                "player_1_wins": self._count_field_wins(
                    processed_actions["player_0"], processed_actions["player_1"]
                )[1],
                "rewards": rewards.copy(),
            }
        )

        # Check if game is over
        terminated = self._check_game_over()

        # Prepare return values
        observations = self._get_observations()
        truncated = {
            agent: False for agent in self.agents
        }  # No truncation in this environment
        truncated["__all__"] = False
        info = self._get_info()

        return observations, rewards, terminated, truncated, info

    def _process_action(self, action: np.ndarray) -> np.ndarray:
        """Process and validate a single player's action."""
        action = np.array(action, dtype=np.int32)
        action = np.clip(action, 0, self.num_total_units)

        # Ensure total allocation doesn't exceed available units
        total_allocated = np.sum(action)
        if total_allocated > self.num_total_units:
            # Proportionally reduce allocations to fit within constraint
            action = (action * self.num_total_units / total_allocated).astype(np.int32)
            # Handle rounding errors by adjusting the largest allocation
            diff = self.num_total_units - np.sum(action)
            if diff > 0:
                max_idx = np.argmax(action)
                action[max_idx] += diff

        return action

    def _resolve_battle(
        self, allocation_0: np.ndarray, allocation_1: np.ndarray
    ) -> Dict[str, float]:
        """Resolve the battle and return rewards for both players."""
        player_0_wins, player_1_wins, ties = self._count_field_wins(
            allocation_0, allocation_1
        )

        # Determine round winner and assign rewards
        if player_0_wins > player_1_wins:
            self.scores["player_0"] += 1
            rewards = {"player_0": 1.0, "player_1": -1.0}
        elif player_1_wins > player_0_wins:
            self.scores["player_1"] += 1
            rewards = {"player_0": -1.0, "player_1": 1.0}
        else:
            rewards = {"player_0": 0.0, "player_1": 0.0}  # Tie

        # Optional: Add reward shaping based on field advantage
        field_advantage_0 = (player_0_wins - player_1_wins) * 0.1
        rewards["player_0"] += field_advantage_0
        rewards["player_1"] -= field_advantage_0

        return rewards

    def _count_field_wins(
        self, allocation_0: np.ndarray, allocation_1: np.ndarray
    ) -> Tuple[int, int, int]:
        """Count field wins for both players."""
        player_0_wins = np.sum(allocation_0 > allocation_1)
        player_1_wins = np.sum(allocation_1 > allocation_0)
        ties = np.sum(allocation_0 == allocation_1)
        return player_0_wins, player_1_wins, ties

    def _check_game_over(self) -> Dict[str, bool]:
        """Check if the game should end and return termination flags."""
        terminated = {agent: False for agent in self.agents}

        # Game ends if max rounds reached
        if self.current_round > self.num_rounds:
            self.game_over = True
            if self.scores["player_0"] > self.scores["player_1"]:
                self.winner = "player_0"
            elif self.scores["player_1"] > self.scores["player_0"]:
                self.winner = "player_1"
            else:
                self.winner = "tie"
            terminated = {agent: True for agent in self.agents}
            terminated["__all__"] = True
            return terminated

        # Early termination if one player has majority of possible rounds
        rounds_needed_to_win = (self.num_rounds // 2) + 1
        if self.scores["player_0"] >= rounds_needed_to_win:
            self.game_over = True
            self.winner = "player_0"
            terminated = {agent: True for agent in self.agents}
            terminated["__all__"] = True
        elif self.scores["player_1"] >= rounds_needed_to_win:
            self.game_over = True
            self.winner = "player_1"
            terminated = {agent: True for agent in self.agents}
            terminated["__all__"] = True
        else:
            terminated["__all__"] = False

        return terminated

    def _get_observations(self) -> Dict[str, np.ndarray]:
        """Get observations for both players."""
        observations = {}

        for agent in self.agents:
            opponent = "player_1" if agent == "player_0" else "player_0"

            obs = np.array(
                [
                    self.current_round,
                    self.scores[agent],  # Own score
                    self.scores[opponent],  # Opponent score
                    *self.last_allocations[opponent],  # Opponent's last allocation
                ],
                dtype=np.float32,
            )
            observations[agent] = obs

        return observations

    def _get_info(self) -> Dict[str, Any]:
        """Get additional information about the current state."""
        # RLlib requires info dict keys to match agent IDs or use '__common__'
        common_info = {
            "current_round": self.current_round,
            "scores": self.scores.copy(),
            "game_over": self.game_over,
            "winner": self.winner,
            "rounds_remaining": max(0, self.num_rounds - self.current_round + 1),
            "round_history": self.round_history.copy(),
        }

        # Return info for each agent plus common info
        info = {}
        for agent in self.agents:
            info[agent] = {}  # Agent-specific info (empty for now)
        info["__common__"] = common_info  # Common info for all agents

        return info

    def render(self):
        """Render the environment."""
        if self.render_mode == "ansi" or self.render_mode == "human":
            return self._render_text()
        return None

    def _render_text(self) -> str:
        """Render game state as text."""
        lines = []
        lines.append("=" * 60)
        lines.append(
            f"COLONEL BLOTTO MARL - Round {self.current_round}/{self.num_rounds}"
        )
        lines.append(
            f"Score: Player 0: {self.scores['player_0']} - Player 1: {self.scores['player_1']}"
        )
        lines.append("=" * 60)

        if len(self.round_history) > 0:
            last_round = self.round_history[-1]
            lines.append(f"Last Round ({last_round['round']}):")
            lines.append(f"Player 0 allocation: {last_round['player_0_allocation']}")
            lines.append(f"Player 1 allocation: {last_round['player_1_allocation']}")
            lines.append(
                f"Fields won: Player 0: {last_round['player_0_wins']}, "
                f"Player 1: {last_round['player_1_wins']}"
            )
            lines.append(f"Rewards: {last_round['rewards']}")
            lines.append("")

        if self.game_over:
            lines.append(f"GAME OVER - Winner: {self.winner}")
        else:
            lines.append(f"Units to allocate: {self.num_total_units}")
            lines.append(f"Fields: {self.num_fields}")

        lines.append("=" * 60)

        output = "\n".join(lines)
        if self.render_mode == "human":
            print(output)
        return output


class MultiAgentWrapper:
    """
    Wrapper to make the environment compatible with popular MARL libraries like RLlib.

    This wrapper provides additional utilities for MARL training frameworks.
    """

    def __init__(self, env: SimultaneousBlottoEnv):
        self.env = env
        self.agents = env.agents
        self.num_agents = env.num_agents

        # Expose spaces for MARL libraries
        self.action_space = env.action_space
        self.observation_space = env.observation_space

    def reset(self, **kwargs):
        """Reset wrapper."""
        return self.env.reset(**kwargs)

    def step(self, actions: Dict[str, np.ndarray]):
        """Step wrapper."""
        return self.env.step(actions)

    def render(self, **kwargs):
        """Render wrapper."""
        return self.env.render(**kwargs)

    def close(self):
        """Close wrapper."""
        pass

    def get_agent_ids(self):
        """Get list of agent IDs."""
        return self.agents.copy()


# Utility functions for MARL training
def create_marl_blotto_env(**kwargs):
    """Factory function to create MARL Colonel Blotto environment."""
    return SimultaneousBlottoEnv(**kwargs)


def create_wrapped_marl_env(**kwargs):
    """Factory function to create wrapped MARL environment."""
    base_env = SimultaneousBlottoEnv(**kwargs)
    return MultiAgentWrapper(base_env)
