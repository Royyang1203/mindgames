"""
Ray RLlib MAPPO Training for Colonel Blotto with YAML Configuration

This script trains MAPPO agents using Ray RLlib based on YAML configuration files.

Usage:
    python src/rl/train_mappo_ray.py --config config/mappo_blotto.yaml
    python src/rl/train_mappo_ray.py --config config/mappo_blotto.yaml --resume ./checkpoints/latest
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict

import yaml

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    import ray
    from ray import tune
    from ray.rllib.algorithms.ppo import PPO, PPOConfig
    from ray.rllib.env.multi_agent_env import MultiAgentEnv
    from ray.rllib.policy.policy import PolicySpec
    from ray.rllib.utils.framework import try_import_torch

    RLLIB_AVAILABLE = True
    torch, _ = try_import_torch()
except ImportError as e:
    RLLIB_AVAILABLE = False
    print(f"Ray RLlib not available: {e}")
    print("Install with: pip install ray[rllib]")

import numpy as np

from mindgames.envs import ColonelBlottoMARLEnv as SimultaneousBlottoEnv


class RLlibBlottoEnv(MultiAgentEnv):
    """Ray RLlib compatible wrapper for Colonel Blotto MARL environment."""

    def __init__(self, config: Dict[str, Any] = None):
        config = config or {}

        # Extract environment parameters from config
        env_config = config.get("env_config", {})
        self.env = SimultaneousBlottoEnv(**env_config)

        # Required MultiAgentEnv attributes
        self.agents = self.env.agents
        self._num_agents = len(self.agents)

        # Expose spaces
        self._agent_ids = set(self.agents)
        self._observation_space = self.env.observation_space
        self._action_space = self.env.action_space

        # Store config for debugging
        self.config = config

    def reset(self, *, seed=None, options=None):
        """Reset environment and return initial observations."""
        obs, info = self.env.reset(seed=seed, options=options)
        return obs, info

    def step(self, action_dict: Dict[str, np.ndarray]):
        """Step environment with actions from all agents."""
        obs, rewards, terminated, truncated, info = self.env.step(action_dict)

        # Return the full 5-tuple that RLlib expects
        return obs, rewards, terminated, truncated, info

    def render(self, mode="human"):
        """Render environment."""
        return self.env.render()

    def close(self):
        """Close environment."""
        pass

    @property
    def observation_space(self):
        # Return dict of observation spaces for each agent
        return {agent: self._observation_space for agent in self.agents}

    @property
    def action_space(self):
        # Return dict of action spaces for each agent
        return {agent: self._action_space for agent in self.agents}

    @property
    def num_agents(self):
        return self._num_agents


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        print(f"Configuration loaded from: {config_path}")
        return config
    except FileNotFoundError:
        print(f"Configuration file not found: {config_path}")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"Error parsing YAML configuration: {e}")
        sys.exit(1)


def create_rllib_config(config: Dict[str, Any]) -> PPOConfig:
    """Create RLlib PPO configuration from YAML config."""

    # Create a sample environment to get spaces
    sample_env = RLlibBlottoEnv({"env_config": config["env_config"]})

    # Define policies based on configuration
    multiagent_config = config.get("multiagent", {})
    shared_policy = multiagent_config.get("shared_policy", True)

    if shared_policy:
        # Shared policy for both agents - use single agent's space
        policies = {
            "shared_policy": PolicySpec(
                policy_class=None,  # Use default
                observation_space=sample_env._observation_space,  # Single space, not dict
                action_space=sample_env._action_space,  # Single space, not dict
                config={},
            )
        }
        policy_mapping_fn = lambda agent_id, episode, **kwargs: "shared_policy"
    else:
        # Individual policies for each agent - use single agent's space for each policy
        policies = {}
        for agent_id in sample_env.agents:
            policies[f"policy_{agent_id}"] = PolicySpec(
                policy_class=None,
                observation_space=sample_env._observation_space,  # Single space, not dict
                action_space=sample_env._action_space,  # Single space, not dict
                config={},
            )
        policy_mapping_fn = lambda agent_id, episode, **kwargs: f"policy_{agent_id}"

    # Extract configuration sections
    training_config = config.get("training", {})
    ppo_config_section = config.get("ppo_config", {})
    model_config = config.get("model", {})
    resources_config = config.get("resources", {})
    evaluation_config = config.get("evaluation", {})
    advanced_config = config.get("advanced", {})
    debug_config = config.get("debug", {})

    # Create PPO configuration - using legacy API for stability
    rllib_config = (
        PPOConfig()
        .environment(
            env=RLlibBlottoEnv, env_config={"env_config": config["env_config"]}
        )
        .framework(training_config.get("framework", "torch"))
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .training(
            lr=ppo_config_section.get("lr", 3e-4),
            gamma=ppo_config_section.get("gamma", 0.99),
            lambda_=ppo_config_section.get("lambda", 0.95),
            clip_param=ppo_config_section.get("clip_param", 0.2),
            entropy_coeff=ppo_config_section.get("entropy_coeff", 0.01),
            vf_loss_coeff=ppo_config_section.get("vf_loss_coeff", 0.5),
            train_batch_size=training_config.get("train_batch_size", 4000),
            model=model_config,
        )
        .env_runners(
            num_env_runners=training_config.get("num_workers", 4),
            num_envs_per_env_runner=training_config.get("num_envs_per_worker", 1),
            rollout_fragment_length=training_config.get("rollout_fragment_length", 200),
            batch_mode=advanced_config.get("batch_mode", "complete_episodes"),
        )
        .multi_agent(
            policies=policies,
            policy_mapping_fn=policy_mapping_fn,
        )
        .resources(
            num_gpus=resources_config.get("num_gpus", 0),
            num_cpus_per_worker=1,
            num_gpus_per_worker=resources_config.get("num_gpus_per_worker", 0),
        )
        .debugging(
            log_level=config.get("logging", {}).get("log_level", "INFO"),
            seed=debug_config.get("seed", None),
        )
    )

    # Add evaluation configuration if specified
    if evaluation_config.get("evaluation_interval", 0) > 0:
        rllib_config = rllib_config.evaluation(
            evaluation_interval=evaluation_config.get("evaluation_interval", 50),
            evaluation_duration=evaluation_config.get("evaluation_duration", 10),
            evaluation_num_env_runners=1,  # Required for parallel evaluation
            evaluation_parallel_to_training=evaluation_config.get(
                "evaluation_parallel_to_training",
                False,  # Set to False by default
            ),
        )

    return rllib_config


def setup_directories(config: Dict[str, Any]):
    """Create necessary directories for checkpoints and logs."""
    checkpoint_config = config.get("checkpoint", {})
    logging_config = config.get("logging", {})

    # Create checkpoint directory
    checkpoint_dir = checkpoint_config.get(
        "checkpoint_dir", "./checkpoints/mappo_blotto"
    )
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Create tensorboard log directory
    tensorboard_dir = logging_config.get("tensorboard_dir", "./logs/tensorboard")
    os.makedirs(tensorboard_dir, exist_ok=True)

    return checkpoint_dir, tensorboard_dir


def train_mappo(config: Dict[str, Any], resume_path: str = None):
    """Train MAPPO agents using Ray RLlib."""

    if not RLLIB_AVAILABLE:
        print("Ray RLlib is not available. Please install with: pip install ray[rllib]")
        return

    # Setup directories
    checkpoint_dir, tensorboard_dir = setup_directories(config)

    # Initialize Ray
    resources_config = config.get("resources", {})
    if not ray.is_initialized():
        ray.init(
            num_cpus=resources_config.get("num_cpus", 8),
            num_gpus=resources_config.get("num_gpus", 0),
            ignore_reinit_error=True,
        )

    # Print configuration summary
    print("=" * 60)
    print("MAPPO Training Configuration Summary")
    print("=" * 60)
    env_config = config["env_config"]
    training_config = config.get("training", {})
    print(
        f"Environment: {env_config['num_fields']} fields, {env_config['num_total_units']} units, {env_config['num_rounds']} rounds"
    )
    print(
        f"Training: {training_config.get('training_iterations', 1000)} iterations, {training_config.get('num_workers', 4)} workers"
    )
    print(
        f"Policy: {'Shared' if config.get('multiagent', {}).get('shared_policy', True) else 'Individual'}"
    )
    print(f"Checkpoint dir: {checkpoint_dir}")
    print(f"TensorBoard dir: {tensorboard_dir}")
    print("=" * 60)

    # Create RLlib configuration
    rllib_config = create_rllib_config(config)

    # Create algorithm
    algo = rllib_config.build()

    # Resume from checkpoint if specified
    if resume_path:
        print(f"Resuming training from: {resume_path}")
        algo.restore(resume_path)

    # Training configuration
    training_config = config.get("training", {})
    checkpoint_config = config.get("checkpoint", {})
    logging_config = config.get("logging", {})

    training_iterations = training_config.get("training_iterations", 1000)
    save_freq = checkpoint_config.get("save_freq", 100)
    print_freq = logging_config.get("print_freq", 10)

    # Training loop
    best_reward = float("-inf")
    results_history = []

    try:
        print("\nStarting MAPPO training...")
        print("Press Ctrl+C to stop training and save checkpoint.")

        for iteration in range(training_iterations):
            # Train
            result = algo.train()
            results_history.append(result)

            # Extract metrics
            episode_reward_mean = result.get("episode_reward_mean", 0)
            episode_len_mean = result.get("episode_len_mean", 0)

            # Print progress
            if iteration % print_freq == 0:
                print(f"\nIteration {iteration}:")
                print(f"  Episode reward mean: {episode_reward_mean:.3f}")
                print(f"  Episode length mean: {episode_len_mean:.1f}")
                print(f"  Training time: {result.get('time_this_iter_s', 0):.1f}s")

                # Print policy-specific metrics if available
                if "policy_reward_mean" in result:
                    for policy_id, reward in result["policy_reward_mean"].items():
                        print(f"  {policy_id} reward: {reward:.3f}")

                # Print evaluation results if available
                if "evaluation" in result:
                    eval_reward = result["evaluation"].get("episode_reward_mean", 0)
                    print(f"  Evaluation reward: {eval_reward:.3f}")

            # Save best model
            if episode_reward_mean > best_reward:
                best_reward = episode_reward_mean
                save_all = checkpoint_config.get("save_all", False)
                if save_all:
                    # Save best model with unique name
                    best_checkpoint_dir = os.path.join(
                        checkpoint_dir,
                        f"best_model_iter_{iteration:06d}_reward_{best_reward:.3f}",
                    )
                    best_checkpoint = algo.save(best_checkpoint_dir)
                else:
                    best_checkpoint_dir = os.path.join(checkpoint_dir, "best_model")
                    best_checkpoint = algo.save(best_checkpoint_dir)
                print(
                    f"  New best model saved: {best_checkpoint} (reward: {best_reward:.3f})"
                )

            # Save checkpoint periodically
            if iteration % save_freq == 0 and iteration > 0:
                # Check if we should save all checkpoints
                save_all = checkpoint_config.get("save_all", False)
                if save_all:
                    # Create unique checkpoint directory for each save
                    unique_checkpoint_dir = os.path.join(
                        checkpoint_dir, f"checkpoint_{iteration:06d}"
                    )
                    checkpoint_path = algo.save(unique_checkpoint_dir)
                else:
                    checkpoint_path = algo.save(checkpoint_dir)
                print(f"  Checkpoint saved: {checkpoint_path}")

    except KeyboardInterrupt:
        print("\n" + "=" * 60)
        print("Training interrupted by user")

    finally:
        # Final evaluation
        print("\nRunning final evaluation...")
        try:
            final_results = evaluate_policy(algo, config)
            print("Final evaluation results:")
            for key, value in final_results.items():
                print(f"  {key}: {value}")
        except Exception as e:
            print(f"Final evaluation failed: {e}")

        # Save final model
        try:
            final_checkpoint = algo.save(checkpoint_dir)
            print(f"Final model saved: {final_checkpoint}")
        except Exception as e:
            print(f"Failed to save final model: {e}")

        # Cleanup
        algo.stop()
        ray.shutdown()

    return results_history


def evaluate_policy(algo, config: Dict[str, Any], num_episodes: int = 10):
    """Evaluate trained policy."""

    # Create evaluation environment
    eval_env = RLlibBlottoEnv({"env_config": config["env_config"]})

    episode_rewards = []
    win_counts = {"player_0": 0, "player_1": 0, "tie": 0}

    shared_policy = config.get("multiagent", {}).get("shared_policy", True)

    for episode in range(num_episodes):
        obs, info = eval_env.reset()
        episode_reward = {agent: 0 for agent in eval_env.agents}
        done = False

        while not done:
            # Get actions from trained policy
            actions = {}
            for agent_id in eval_env.agents:
                policy_id = "shared_policy" if shared_policy else f"policy_{agent_id}"
                action = algo.compute_single_action(obs[agent_id], policy_id=policy_id)
                actions[agent_id] = action

            # Step environment
            obs, rewards, dones, info = eval_env.step(actions)

            # Accumulate rewards
            for agent_id in eval_env.agents:
                episode_reward[agent_id] += rewards[agent_id]

            done = dones["__all__"]

        # Record results
        episode_rewards.append(episode_reward)
        # Extract winner from common info
        common_info = info.get("__common__", {})
        winner = common_info.get("winner", "tie")
        win_counts[winner] += 1

        if episode < 3:  # Show first few episodes
            print(f"    Episode {episode + 1}: {episode_reward}, winner: {winner}")

    # Calculate statistics
    avg_rewards = {}
    for agent_id in eval_env.agents:
        agent_rewards = [ep[agent_id] for ep in episode_rewards]
        avg_rewards[agent_id] = np.mean(agent_rewards)

    win_rates = {k: v / num_episodes for k, v in win_counts.items()}

    return {
        "avg_rewards": avg_rewards,
        "win_rates": win_rates,
        "win_counts": win_counts,
    }


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="MAPPO training for Colonel Blotto with YAML config"
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--resume", type=str, default=None, help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--evaluate-only", action="store_true", help="Only evaluate, do not train"
    )

    args = parser.parse_args()

    # Validate RLlib availability
    if not RLLIB_AVAILABLE:
        print("Error: Ray RLlib is required for this script.")
        print("Install with: pip install ray[rllib]")
        return

    # Load configuration
    config = load_config(args.config)

    if args.evaluate_only:
        if not args.resume:
            print("Error: --resume is required for evaluation-only mode")
            return

        # Initialize Ray for evaluation
        resources_config = config.get("resources", {})
        ray.init(
            num_cpus=resources_config.get("num_cpus", 8),
            num_gpus=resources_config.get("num_gpus", 0),
            ignore_reinit_error=True,
        )

        # Load model and evaluate
        rllib_config = create_rllib_config(config)
        algo = rllib_config.build()
        algo.restore(args.resume)

        print("Running evaluation...")
        results = evaluate_policy(algo, config, num_episodes=20)
        print("Evaluation results:")
        for key, value in results.items():
            print(f"  {key}: {value}")

        algo.stop()
        ray.shutdown()
    else:
        # Start training
        results = train_mappo(config, args.resume)
        print("\nTraining completed successfully!")

        # Print tensorboard command
        tensorboard_dir = config.get("logging", {}).get(
            "tensorboard_dir", "./logs/tensorboard"
        )
        print("\nTo visualize training progress:")
        print(f"  tensorboard --logdir {tensorboard_dir}")


if __name__ == "__main__":
    main()
