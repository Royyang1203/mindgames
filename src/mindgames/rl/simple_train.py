"""
簡化的 MAPPO 訓練腳本 - 所有代碼在一個文件中避免模塊導入問題

這個腳本將環境和訓練代碼都放在同一個文件中，避免 Ray 工作者的模塊導入問題。
"""

import argparse
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

# Ray RLlib imports
try:
    import ray
    from ray.rllib.algorithms.ppo import PPO, PPOConfig
    from ray.rllib.env.multi_agent_env import MultiAgentEnv
    from ray.rllib.policy.policy import PolicySpec

    RLLIB_AVAILABLE = True
except ImportError:
    RLLIB_AVAILABLE = False
    print("Ray RLlib not available. Install with: pip install ray[rllib]")


class SimultaneousBlottoEnv(gym.Env):
    """Colonel Blotto MARL environment."""

    metadata = {"render_modes": ["human", "ansi"], "render_fps": 4}

    def __init__(
        self,
        num_fields: int = 3,
        num_total_units: int = 20,
        num_rounds: int = 10,
        render_mode: Optional[str] = None,
    ):
        super().__init__()

        self.num_fields = max(2, min(num_fields, 10))
        self.num_total_units = max(num_total_units, self.num_fields)
        self.num_rounds = num_rounds
        self.render_mode = render_mode

        self.agents = ["player_0", "player_1"]
        self.num_agents = len(self.agents)

        self.action_space = spaces.MultiDiscrete(
            [self.num_total_units + 1] * self.num_fields
        )
        obs_size = 3 + self.num_fields
        self.observation_space = spaces.Box(
            low=0,
            high=max(self.num_rounds, self.num_total_units),
            shape=(obs_size,),
            dtype=np.float32,
        )

        self.reset()

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Reset the environment."""
        super().reset(seed=seed)

        self.current_round = 1
        self.scores = {"player_0": 0, "player_1": 0}
        self.last_allocations = {
            "player_0": np.zeros(self.num_fields, dtype=np.int32),
            "player_1": np.zeros(self.num_fields, dtype=np.int32),
        }
        self.game_over = False
        self.winner = None
        self.round_history = []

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
        """Execute one step."""
        if self.game_over:
            raise RuntimeError("Game is over. Please reset the environment.")

        processed_actions = {}
        for agent in self.agents:
            if agent not in actions:
                raise ValueError(f"Missing action for {agent}")
            processed_actions[agent] = self._process_action(actions[agent])

        rewards = self._resolve_battle(
            processed_actions["player_0"], processed_actions["player_1"]
        )

        self.current_round += 1
        self.last_allocations = processed_actions.copy()

        self.round_history.append(
            {
                "round": self.current_round - 1,
                "player_0_allocation": processed_actions["player_0"].copy(),
                "player_1_allocation": processed_actions["player_1"].copy(),
                "rewards": rewards.copy(),
            }
        )

        terminated = self._check_game_over()
        observations = self._get_observations()
        truncated = {agent: False for agent in self.agents}
        truncated["__all__"] = False  # Add __all__ key for truncated
        info = self._get_info()

        return observations, rewards, terminated, truncated, info

    def _process_action(self, action: np.ndarray) -> np.ndarray:
        """Process and validate action."""
        action = np.array(action, dtype=np.int32)
        action = np.clip(action, 0, self.num_total_units)

        total_allocated = np.sum(action)
        if total_allocated > self.num_total_units:
            action = (action * self.num_total_units / total_allocated).astype(np.int32)
            diff = self.num_total_units - np.sum(action)
            if diff > 0:
                max_idx = np.argmax(action)
                action[max_idx] += diff

        return action

    def _resolve_battle(
        self, allocation_0: np.ndarray, allocation_1: np.ndarray
    ) -> Dict[str, float]:
        """Resolve battle and return rewards."""
        player_0_wins = np.sum(allocation_0 > allocation_1)
        player_1_wins = np.sum(allocation_1 > allocation_0)

        if player_0_wins > player_1_wins:
            self.scores["player_0"] += 1
            rewards = {"player_0": 1.0, "player_1": -1.0}
        elif player_1_wins > player_0_wins:
            self.scores["player_1"] += 1
            rewards = {"player_0": -1.0, "player_1": 1.0}
        else:
            rewards = {"player_0": 0.0, "player_1": 0.0}

        # Add field advantage reward shaping
        field_advantage_0 = (player_0_wins - player_1_wins) * 0.1
        rewards["player_0"] += field_advantage_0
        rewards["player_1"] -= field_advantage_0

        return rewards

    def _check_game_over(self) -> Dict[str, bool]:
        """Check if game should end."""
        terminated = {agent: False for agent in self.agents}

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
                    self.scores[agent],
                    self.scores[opponent],
                    *self.last_allocations[opponent],
                ],
                dtype=np.float32,
            )
            observations[agent] = obs

        return observations

    def _get_info(self) -> Dict[str, Any]:
        """Get additional information - format for multi-agent."""
        base_info = {
            "current_round": self.current_round,
            "scores": self.scores.copy(),
            "game_over": self.game_over,
            "winner": self.winner,
            "rounds_remaining": max(0, self.num_rounds - self.current_round + 1),
        }

        # Return info for each agent plus common info
        return {
            "player_0": base_info.copy(),
            "player_1": base_info.copy(),
            "__common__": base_info,  # Common info for all agents
        }

    def render(self):
        """Render the environment."""
        if self.render_mode == "ansi" or self.render_mode == "human":
            lines = []
            lines.append("=" * 50)
            lines.append(
                f"COLONEL BLOTTO - Round {self.current_round}/{self.num_rounds}"
            )
            lines.append(
                f"Score: Player 0: {self.scores['player_0']} - Player 1: {self.scores['player_1']}"
            )

            if len(self.round_history) > 0:
                last_round = self.round_history[-1]
                lines.append(
                    f"Last Round: P0={last_round['player_0_allocation']}, P1={last_round['player_1_allocation']}"
                )

            if self.game_over:
                lines.append(f"GAME OVER - Winner: {self.winner}")

            lines.append("=" * 50)
            output = "\n".join(lines)

            if self.render_mode == "human":
                print(output)
            return output


class RLlibBlottoEnv(MultiAgentEnv):
    """RLlib wrapper for Colonel Blotto environment."""

    def __init__(self, config: Dict[str, Any] = None):
        config = config or {}
        env_config = config.get("env_config", {})
        self.env = SimultaneousBlottoEnv(**env_config)

        self.agents = self.env.agents
        self._num_agents = len(self.agents)

        self._agent_ids = set(self.agents)
        self._observation_space = self.env.observation_space
        self._action_space = self.env.action_space

        self.config = config

    def reset(self, *, seed=None, options=None):
        """Reset environment."""
        obs, info = self.env.reset(seed=seed, options=options)
        return obs, info

    def step(self, action_dict: Dict[str, np.ndarray]):
        """Step environment."""
        obs, rewards, terminated, truncated, info = self.env.step(action_dict)

        # RLlib internal wrapper expects 5 values: obs, rewards, terminated, truncated, info
        # This is the new gymnasium format
        return obs, rewards, terminated, truncated, info

    def render(self, mode="human"):
        """Render environment."""
        return self.env.render()

    def close(self):
        """Close environment."""
        pass

    @property
    def observation_space(self):
        return {agent: self._observation_space for agent in self.agents}

    @property
    def action_space(self):
        return {agent: self._action_space for agent in self.agents}

    @property
    def num_agents(self):
        return self._num_agents


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def train_mappo(config_path: str):
    """Train MAPPO agents."""
    if not RLLIB_AVAILABLE:
        print("Ray RLlib is not available!")
        return

    # Load config
    config = load_config(config_path)

    # Initialize Ray
    ray.init(num_cpus=4, num_gpus=0, ignore_reinit_error=True)

    print("Starting MAPPO training...")
    print(f"Environment: {config['env_config']}")

    # Create sample environment for spaces
    sample_env = RLlibBlottoEnv({"env_config": config["env_config"]})

    # Define shared policy
    policies = {
        "shared_policy": PolicySpec(
            policy_class=None,
            observation_space=sample_env.observation_space["player_0"],
            action_space=sample_env.action_space["player_0"],
            config={},
        )
    }

    policy_mapping_fn = lambda agent_id, episode, **kwargs: "shared_policy"

    # Create PPO configuration - simplified
    ppo_config = (
        PPOConfig()
        .environment(
            env=RLlibBlottoEnv, env_config={"env_config": config["env_config"]}
        )
        .framework("torch")
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .training(
            lr=3e-4,
            gamma=0.99,
            lambda_=0.95,
            clip_param=0.2,
            entropy_coeff=0.01,
            vf_loss_coeff=0.5,
            train_batch_size=2000,  # Smaller for testing
        )
        .env_runners(
            num_env_runners=1,  # Only 1 worker for simplicity
            num_envs_per_env_runner=1,
            rollout_fragment_length=100,
        )
        .multi_agent(
            policies=policies,
            policy_mapping_fn=policy_mapping_fn,
        )
        .resources(
            num_gpus=0,
        )
        .debugging(
            log_level="INFO",
        )
    )

    # Build algorithm
    algo = ppo_config.build()

    try:
        print("Training started...")

        # Training loop
        for iteration in range(50):  # Short training for testing
            result = algo.train()

            if iteration % 10 == 0:
                episode_reward_mean = result.get("episode_reward_mean", 0)
                episode_len_mean = result.get("episode_len_mean", 0)
                print(f"Iteration {iteration}:")
                print(f"  Episode reward mean: {episode_reward_mean:.3f}")
                print(f"  Episode length mean: {episode_len_mean:.1f}")

        print("Training completed!")

        # Simple evaluation
        print("\nRunning evaluation...")
        eval_env = RLlibBlottoEnv({"env_config": config["env_config"]})

        for game in range(3):
            obs, info = eval_env.reset()
            episode_reward = {agent: 0 for agent in eval_env.agents}

            while True:
                actions = {}
                for agent_id in eval_env.agents:
                    action = algo.compute_single_action(
                        obs[agent_id], policy_id="shared_policy"
                    )
                    actions[agent_id] = action

                obs, rewards, dones, info = eval_env.step(actions)

                for agent_id in eval_env.agents:
                    episode_reward[agent_id] += rewards[agent_id]

                if dones["__all__"]:
                    break

            print(
                f"Game {game + 1}: {episode_reward}, winner: {info.get('winner', 'unknown')}"
            )

    finally:
        algo.stop()
        ray.shutdown()


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Simple MAPPO training for Colonel Blotto"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/mappo_blotto_simple.yaml",
        help="Path to YAML configuration file",
    )

    args = parser.parse_args()

    if not RLLIB_AVAILABLE:
        print("Error: Ray RLlib is required for this script.")
        print("Install with: pip install ray[rllib]")
        return

    train_mappo(args.config)


if __name__ == "__main__":
    main()
