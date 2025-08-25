"""
Colonel Blotto Gymnasium Environment for Reinforcement Learning

This module implements a Gymnasium-compliant environment for the Colonel Blotto game,
allowing RL agents to be trained on this strategic resource allocation game.
"""

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class ColonelBlottoGymEnv(gym.Env):
    """
    Colonel Blotto game environment following Gymnasium interface.

    In this game, two players allocate a fixed number of units across multiple fields.
    The player with more units on a field wins that field. The player who wins the
    majority of fields wins the round. The game continues for multiple rounds.

    Action Space: MultiDiscrete - allocation of units to each field
    Observation Space: Box - current game state including scores, round info, and opponent's last allocation

    Args:
        num_fields (int): Number of fields to allocate units to (default: 3)
        num_total_units (int): Total units each player can allocate per round (default: 20)
        num_rounds (int): Maximum number of rounds in a game (default: 10)
        opponent_policy (str): Strategy for opponent ('random', 'uniform', 'greedy') (default: 'random')
    """

    metadata = {"render_modes": ["human", "ansi"], "render_fps": 4}

    def __init__(
        self,
        num_fields: int = 3,
        num_total_units: int = 20,
        num_rounds: int = 10,
        opponent_policy: str = "random",
        render_mode: Optional[str] = None,
    ):
        super().__init__()

        # Game parameters
        self.num_fields = max(2, min(num_fields, 10))  # Limit to reasonable range
        self.num_total_units = max(num_total_units, self.num_fields)
        self.num_rounds = num_rounds
        self.opponent_policy = opponent_policy
        self.render_mode = render_mode

        # Action space: allocation of units to each field
        # Each field can receive 0 to num_total_units units (subject to total constraint)
        self.action_space = spaces.MultiDiscrete(
            [self.num_total_units + 1] * self.num_fields
        )

        # Observation space: [current_round, player_score, opponent_score,
        #                    opponent_last_allocation (num_fields), units_remaining]
        obs_size = (
            3 + self.num_fields + 1
        )  # round, scores, opponent allocation, units remaining
        self.observation_space = spaces.Box(
            low=0,
            high=max(self.num_rounds, self.num_total_units),
            shape=(obs_size,),
            dtype=np.float32,
        )

        # Game state
        self.reset()

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)

        # Initialize game state
        self.current_round = 1
        self.player_score = 0
        self.opponent_score = 0
        self.opponent_last_allocation = np.zeros(self.num_fields, dtype=np.int32)
        self.game_over = False
        self.winner = None

        # Game history for analysis
        self.round_history = []

        observation = self._get_observation()
        info = self._get_info()

        return observation, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one step in the environment."""
        if self.game_over:
            raise RuntimeError("Game is over. Please reset the environment.")

        # Validate and process action
        player_allocation = self._process_action(action)

        # Generate opponent action
        opponent_allocation = self._generate_opponent_action()

        # Resolve battle for this round
        reward = self._resolve_battle(player_allocation, opponent_allocation)

        # Update game state
        self.current_round += 1
        self.opponent_last_allocation = opponent_allocation

        # Store round history
        self.round_history.append(
            {
                "round": self.current_round - 1,
                "player_allocation": player_allocation.copy(),
                "opponent_allocation": opponent_allocation.copy(),
                "player_wins": self._count_field_wins(
                    player_allocation, opponent_allocation
                )[0],
                "opponent_wins": self._count_field_wins(
                    player_allocation, opponent_allocation
                )[1],
            }
        )

        # Check if game is over
        terminated = self._check_game_over()

        observation = self._get_observation()
        info = self._get_info()

        return observation, reward, terminated, False, info

    def _process_action(self, action: np.ndarray) -> np.ndarray:
        """Process and validate the action, ensuring it meets game constraints."""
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

    def _generate_opponent_action(self) -> np.ndarray:
        """Generate opponent's action based on the specified policy."""
        if self.opponent_policy == "uniform":
            # Distribute units evenly across fields
            base_allocation = self.num_total_units // self.num_fields
            remainder = self.num_total_units % self.num_fields
            allocation = np.full(self.num_fields, base_allocation, dtype=np.int32)
            # Distribute remainder randomly
            if remainder > 0:
                indices = self.np_random.choice(
                    self.num_fields, remainder, replace=False
                )
                allocation[indices] += 1

        elif self.opponent_policy == "greedy":
            # Put all units in one field (randomly chosen)
            allocation = np.zeros(self.num_fields, dtype=np.int32)
            field_idx = self.np_random.integers(0, self.num_fields)
            allocation[field_idx] = self.num_total_units

        else:  # 'random' or default
            # Random allocation ensuring total doesn't exceed limit
            allocation = self.np_random.multinomial(
                self.num_total_units, np.ones(self.num_fields) / self.num_fields
            ).astype(np.int32)

        return allocation

    def _resolve_battle(
        self, player_allocation: np.ndarray, opponent_allocation: np.ndarray
    ) -> float:
        """Resolve the battle and return reward for the player."""
        player_wins, opponent_wins, ties = self._count_field_wins(
            player_allocation, opponent_allocation
        )

        # Determine round winner
        if player_wins > opponent_wins:
            self.player_score += 1
            round_reward = 1.0
        elif opponent_wins > player_wins:
            self.opponent_score += 1
            round_reward = -1.0
        else:
            round_reward = 0.0  # Tie

        # Additional reward shaping (optional)
        # Small reward for field wins even if round is lost
        field_reward = (player_wins - opponent_wins) * 0.1

        return round_reward + field_reward

    def _count_field_wins(
        self, player_allocation: np.ndarray, opponent_allocation: np.ndarray
    ) -> Tuple[int, int, int]:
        """Count field wins for both players."""
        player_wins = np.sum(player_allocation > opponent_allocation)
        opponent_wins = np.sum(opponent_allocation > player_allocation)
        ties = np.sum(player_allocation == opponent_allocation)
        return player_wins, opponent_wins, ties

    def _check_game_over(self) -> bool:
        """Check if the game should end."""
        # Game ends if max rounds reached
        if self.current_round > self.num_rounds:
            self.game_over = True
            if self.player_score > self.opponent_score:
                self.winner = "player"
            elif self.opponent_score > self.player_score:
                self.winner = "opponent"
            else:
                self.winner = "tie"
            return True

        # Early termination if one player has majority of possible rounds
        rounds_needed_to_win = (self.num_rounds // 2) + 1
        if self.player_score >= rounds_needed_to_win:
            self.game_over = True
            self.winner = "player"
            return True
        elif self.opponent_score >= rounds_needed_to_win:
            self.game_over = True
            self.winner = "opponent"
            return True

        return False

    def _get_observation(self) -> np.ndarray:
        """Get current observation."""
        obs = np.array(
            [
                self.current_round,
                self.player_score,
                self.opponent_score,
                *self.opponent_last_allocation,
                self.num_total_units,  # Always full units available each round
            ],
            dtype=np.float32,
        )
        return obs

    def _get_info(self) -> Dict[str, Any]:
        """Get additional information about the current state."""
        return {
            "current_round": self.current_round,
            "player_score": self.player_score,
            "opponent_score": self.opponent_score,
            "game_over": self.game_over,
            "winner": self.winner,
            "opponent_policy": self.opponent_policy,
            "rounds_remaining": max(0, self.num_rounds - self.current_round + 1),
        }

    def render(self):
        """Render the environment."""
        if self.render_mode == "ansi" or self.render_mode == "human":
            return self._render_text()
        return None

    def _render_text(self) -> str:
        """Render game state as text."""
        lines = []
        lines.append("=" * 50)
        lines.append(f"COLONEL BLOTTO - Round {self.current_round}/{self.num_rounds}")
        lines.append(
            f"Score: Player {self.player_score} - Opponent {self.opponent_score}"
        )
        lines.append("=" * 50)

        if len(self.round_history) > 0:
            last_round = self.round_history[-1]
            lines.append(f"Last Round ({last_round['round']}):")
            lines.append(f"Player allocation:   {last_round['player_allocation']}")
            lines.append(f"Opponent allocation: {last_round['opponent_allocation']}")
            lines.append(
                f"Fields won: Player {last_round['player_wins']}, Opponent {last_round['opponent_wins']}"
            )
            lines.append("")

        if self.game_over:
            lines.append(f"GAME OVER - Winner: {self.winner}")
        else:
            lines.append(f"Units to allocate: {self.num_total_units}")
            lines.append(f"Fields: {self.num_fields}")

        lines.append("=" * 50)

        output = "\n".join(lines)
        if self.render_mode == "human":
            print(output)
        return output


class ColonelBlottoSelfPlayEnv(ColonelBlottoGymEnv):
    """
    Self-play version where two RL agents can play against each other.
    This environment alternates between the two players.
    """

    def __init__(self, **kwargs):
        # Initialize self-play specific attributes first
        self.current_player = 0  # 0 or 1
        self.player_allocations = [None, None]  # Store allocations from both players

        super().__init__(**kwargs)

        # Modify observation space to include current player indicator
        obs_size = 4 + self.num_fields + 1  # +1 for current player indicator
        self.observation_space = spaces.Box(
            low=0,
            high=max(self.num_rounds, self.num_total_units),
            shape=(obs_size,),
            dtype=np.float32,
        )

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """Reset for self-play environment."""
        obs, info = super().reset(seed, options)
        self.current_player = 0
        self.player_allocations = [None, None]
        return self._get_observation(), info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Step function for self-play."""
        if self.game_over:
            raise RuntimeError("Game is over. Please reset the environment.")

        # Store current player's allocation
        processed_action = self._process_action(action)
        self.player_allocations[self.current_player] = processed_action

        # If both players have acted, resolve the round
        if (
            self.player_allocations[0] is not None
            and self.player_allocations[1] is not None
        ):
            # Resolve battle
            reward = self._resolve_battle_selfplay(
                self.player_allocations[0], self.player_allocations[1]
            )

            # Update game state
            self.current_round += 1
            self.opponent_last_allocation = self.player_allocations[
                1 - self.current_player
            ]

            # Store round history
            self.round_history.append(
                {
                    "round": self.current_round - 1,
                    "player_0_allocation": self.player_allocations[0].copy(),
                    "player_1_allocation": self.player_allocations[1].copy(),
                }
            )

            # Reset allocations for next round
            self.player_allocations = [None, None]

            # Check if game is over
            terminated = self._check_game_over()

            # Return reward from perspective of current player
            reward = reward if self.current_player == 0 else -reward
        else:
            # Waiting for other player's action
            reward = 0.0
            terminated = False

        # Switch to next player
        self.current_player = 1 - self.current_player

        observation = self._get_observation()
        info = self._get_info()

        return observation, reward, terminated, False, info

    def _resolve_battle_selfplay(
        self, allocation_0: np.ndarray, allocation_1: np.ndarray
    ) -> float:
        """Resolve battle for self-play (returns reward from player 0's perspective)."""
        player_0_wins, player_1_wins, ties = self._count_field_wins(
            allocation_0, allocation_1
        )

        if player_0_wins > player_1_wins:
            self.player_score += 1  # player_score tracks player 0
            return 1.0
        elif player_1_wins > player_0_wins:
            self.opponent_score += 1  # opponent_score tracks player 1
            return -1.0
        else:
            return 0.0

    def _get_observation(self) -> np.ndarray:
        """Get observation for self-play (includes current player indicator)."""
        obs = np.array(
            [
                self.current_round,
                self.player_score,
                self.opponent_score,
                self.current_player,  # Who is acting now
                *self.opponent_last_allocation,
                self.num_total_units,
            ],
            dtype=np.float32,
        )
        return obs

    def _render_text(self) -> str:
        """Render game state as text for self-play."""
        lines = []
        lines.append("=" * 50)
        lines.append(
            f"COLONEL BLOTTO SELF-PLAY - Round {self.current_round}/{self.num_rounds}"
        )
        lines.append(
            f"Score: Player 0: {self.player_score} - Player 1: {self.opponent_score}"
        )
        lines.append("=" * 50)

        if len(self.round_history) > 0:
            last_round = self.round_history[-1]
            lines.append(f"Last Round ({last_round['round']}):")
            lines.append(f"Player 0 allocation: {last_round['player_0_allocation']}")
            lines.append(f"Player 1 allocation: {last_round['player_1_allocation']}")

            # Calculate field wins for display
            p0_wins = np.sum(
                last_round["player_0_allocation"] > last_round["player_1_allocation"]
            )
            p1_wins = np.sum(
                last_round["player_1_allocation"] > last_round["player_0_allocation"]
            )
            lines.append(f"Fields won: Player 0: {p0_wins}, Player 1: {p1_wins}")
            lines.append("")

        if self.game_over:
            lines.append(f"GAME OVER - Winner: {self.winner}")
        else:
            lines.append(f"Current player: {self.current_player}")
            lines.append(f"Units to allocate: {self.num_total_units}")
            lines.append(f"Fields: {self.num_fields}")

        lines.append("=" * 50)

        output = "\n".join(lines)
        if self.render_mode == "human":
            print(output)
        return output
