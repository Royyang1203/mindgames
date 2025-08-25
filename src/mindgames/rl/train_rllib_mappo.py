"""
Ray RLlib MAPPO Training for Colonel Blotto

This script provides a complete RLlib integration for training MAPPO agents.

Installation:
    pip install ray[rllib] tensorboard

Usage:
    python src/train_rllib_mappo.py --num-workers 4 --training-steps 100000
"""

try:
    import ray
    from ray import tune
    from ray.rllib.algorithms.ppo import PPO, PPOConfig
    from ray.rllib.env.multi_agent_env import MultiAgentEnv
    from ray.rllib.policy.policy import PolicySpec

    RLLIB_AVAILABLE = True
except ImportError:
    RLLIB_AVAILABLE = False
    print("Ray RLlib not available. Install with: pip install ray[rllib]")

import argparse
from typing import Any, Dict

import numpy as np

from envs.marl_blotto import SimultaneousBlottoEnv


class RLlibBlottoEnv(MultiAgentEnv):
    """
    RLlib-compatible wrapper for Colonel Blotto MARL environment.
    """

    def __init__(self, config: Dict[str, Any] = None):
        config = config or {}

        # Extract environment parameters
        env_config = config.get("env_config", {})
        self.env = SimultaneousBlottoEnv(**env_config)

        # Required MultiAgentEnv attributes
        self.agents = self.env.agents
        self.num_agents = len(self.agents)

        # Expose spaces
        self._agent_ids = set(self.agents)
        self._observation_space = self.env.observation_space
        self._action_space = self.env.action_space

    def reset(self, *, seed=None, options=None):
        """Reset environment and return initial observations."""
        obs, info = self.env.reset(seed=seed, options=options)
        return obs, info

    def step(self, action_dict: Dict[str, np.ndarray]):
        """Step environment with actions from all agents."""
        obs, rewards, terminated, truncated, info = self.env.step(action_dict)

        # RLlib expects 'dones' instead of 'terminated'
        dones = terminated.copy()
        dones["__all__"] = all(terminated.values())

        return obs, rewards, dones, info

    def render(self, mode="human"):
        """Render environment."""
        return self.env.render()

    def close(self):
        """Close environment."""
        pass

    @property
    def observation_space(self):
        return self._observation_space

    @property
    def action_space(self):
        return self._action_space


def create_rllib_config(args) -> PPOConfig:
    """Create RLlib PPO configuration for MAPPO training."""

    # Environment configuration
    env_config = {
        "num_fields": args.num_fields,
        "num_total_units": args.num_total_units,
        "num_rounds": args.num_rounds,
    }

    # Create a sample environment to get spaces
    sample_env = RLlibBlottoEnv({"env_config": env_config})

    # Define policies
    if args.shared_policy:
        # Shared policy for both agents
        policies = {
            "shared_policy": PolicySpec(
                policy_class=None,  # Use default
                observation_space=sample_env.observation_space,
                action_space=sample_env.action_space,
                config={},
            )
        }
        policy_mapping_fn = lambda agent_id, episode, **kwargs: "shared_policy"
    else:
        # Individual policies for each agent
        policies = {}
        for agent_id in sample_env.agents:
            policies[f"policy_{agent_id}"] = PolicySpec(
                policy_class=None,
                observation_space=sample_env.observation_space,
                action_space=sample_env.action_space,
                config={},
            )
        policy_mapping_fn = lambda agent_id, episode, **kwargs: f"policy_{agent_id}"

    # Create PPO configuration
    config = (
        PPOConfig()
        .environment(env=RLlibBlottoEnv, env_config={"env_config": env_config})
        .framework("torch")
        .training(
            lr=args.lr,
            gamma=args.gamma,
            lambda_=args.gae_lambda,
            clip_param=args.clip_param,
            entropy_coeff=args.entropy_coeff,
            vf_loss_coeff=args.vf_coeff,
            train_batch_size=args.train_batch_size,
            sgd_minibatch_size=args.sgd_minibatch_size,
            num_sgd_iter=args.num_sgd_iter,
            model={
                "fcnet_hiddens": [args.hidden_size, args.hidden_size],
                "fcnet_activation": "relu",
            },
        )
        .rollouts(
            num_rollout_workers=args.num_workers,
            num_envs_per_worker=1,
            rollout_fragment_length=args.rollout_fragment_length,
        )
        .multi_agent(
            policies=policies,
            policy_mapping_fn=policy_mapping_fn,
        )
        .debugging(log_level="INFO")
        .resources(num_gpus=1 if args.use_gpu else 0)
    )

    return config


def train_mappo(args):
    """Train MAPPO agents using RLlib."""

    if not RLLIB_AVAILABLE:
        print("RLlib is not available. Please install with: pip install ray[rllib]")
        return

    # Initialize Ray
    if not ray.is_initialized():
        ray.init(
            num_cpus=args.num_cpus,
            num_gpus=1 if args.use_gpu else 0,
            ignore_reinit_error=True,
        )

    print("Starting MAPPO training with RLlib...")
    print(
        f"Environment: {args.num_fields} fields, {args.num_total_units} units, {args.num_rounds} rounds"
    )
    print(
        f"Training: {args.training_iterations} iterations, {args.num_workers} workers"
    )
    print(f"Policy: {'Shared' if args.shared_policy else 'Individual'}")

    # Create configuration
    config = create_rllib_config(args)

    # Create algorithm
    algo = config.build()

    # Training loop
    best_reward = float("-inf")
    results_history = []

    try:
        for iteration in range(args.training_iterations):
            # Train
            result = algo.train()
            results_history.append(result)

            # Extract metrics
            episode_reward_mean = result.get("episode_reward_mean", 0)
            episode_len_mean = result.get("episode_len_mean", 0)

            # Print progress
            if iteration % args.print_freq == 0:
                print(f"\nIteration {iteration}:")
                print(f"  Episode reward mean: {episode_reward_mean:.3f}")
                print(f"  Episode length mean: {episode_len_mean:.1f}")
                print(f"  Training time: {result.get('time_this_iter_s', 0):.1f}s")

                # Print policy-specific metrics if available
                if "policy_reward_mean" in result:
                    for policy_id, reward in result["policy_reward_mean"].items():
                        print(f"  {policy_id} reward: {reward:.3f}")

            # Save best model
            if episode_reward_mean > best_reward:
                best_reward = episode_reward_mean
                checkpoint_path = algo.save(args.checkpoint_dir)
                print(
                    f"New best model saved: {checkpoint_path} (reward: {best_reward:.3f})"
                )

            # Save checkpoint periodically
            if iteration % args.checkpoint_freq == 0 and iteration > 0:
                checkpoint_path = algo.save(args.checkpoint_dir)
                print(f"Checkpoint saved: {checkpoint_path}")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user")

    finally:
        # Final evaluation
        print("\nRunning final evaluation...")
        eval_results = evaluate_policy(algo, args)
        print(f"Final evaluation results: {eval_results}")

        # Save final model
        final_checkpoint = algo.save(args.checkpoint_dir)
        print(f"Final model saved: {final_checkpoint}")

        # Cleanup
        algo.stop()
        ray.shutdown()

    return results_history


def evaluate_policy(algo, args, num_episodes: int = 10):
    """Evaluate trained policy."""

    # Create evaluation environment
    env_config = {
        "num_fields": args.num_fields,
        "num_total_units": args.num_total_units,
        "num_rounds": args.num_rounds,
    }
    eval_env = RLlibBlottoEnv({"env_config": env_config})

    episode_rewards = []
    win_counts = {"player_0": 0, "player_1": 0, "tie": 0}

    for episode in range(num_episodes):
        obs, info = eval_env.reset()
        episode_reward = {agent: 0 for agent in eval_env.agents}
        done = False

        while not done:
            # Get actions from trained policy
            actions = {}
            for agent_id in eval_env.agents:
                action = algo.compute_single_action(
                    obs[agent_id],
                    policy_id="shared_policy"
                    if args.shared_policy
                    else f"policy_{agent_id}",
                )
                actions[agent_id] = action

            # Step environment
            obs, rewards, dones, info = eval_env.step(actions)

            # Accumulate rewards
            for agent_id in eval_env.agents:
                episode_reward[agent_id] += rewards[agent_id]

            done = dones["__all__"]

        # Record results
        episode_rewards.append(episode_reward)
        winner = info.get("winner", "tie")
        win_counts[winner] += 1

        if episode < 3:  # Show first few episodes
            print(f"  Episode {episode + 1}: {episode_reward}, winner: {winner}")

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
        description="MAPPO training for Colonel Blotto with RLlib"
    )

    # Environment parameters
    parser.add_argument(
        "--num-fields", type=int, default=3, help="Number of battlefields"
    )
    parser.add_argument(
        "--num-total-units", type=int, default=20, help="Total units per player"
    )
    parser.add_argument("--num-rounds", type=int, default=10, help="Rounds per game")

    # Training parameters
    parser.add_argument(
        "--training-iterations",
        type=int,
        default=1000,
        help="Number of training iterations",
    )
    parser.add_argument(
        "--num-workers", type=int, default=4, help="Number of rollout workers"
    )
    parser.add_argument(
        "--num-cpus", type=int, default=8, help="Number of CPUs for Ray"
    )
    parser.add_argument("--use-gpu", action="store_true", help="Use GPU for training")

    # PPO hyperparameters
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument(
        "--clip-param", type=float, default=0.2, help="PPO clip parameter"
    )
    parser.add_argument(
        "--entropy-coeff", type=float, default=0.01, help="Entropy coefficient"
    )
    parser.add_argument(
        "--vf-coeff", type=float, default=0.5, help="Value function coefficient"
    )
    parser.add_argument(
        "--train-batch-size", type=int, default=4000, help="Training batch size"
    )
    parser.add_argument(
        "--sgd-minibatch-size", type=int, default=128, help="SGD minibatch size"
    )
    parser.add_argument(
        "--num-sgd-iter", type=int, default=10, help="Number of SGD iterations"
    )
    parser.add_argument(
        "--rollout-fragment-length",
        type=int,
        default=200,
        help="Rollout fragment length",
    )
    parser.add_argument("--hidden-size", type=int, default=64, help="Hidden layer size")

    # Policy configuration
    parser.add_argument(
        "--shared-policy", action="store_true", help="Use shared policy for both agents"
    )

    # Logging and checkpointing
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="./checkpoints",
        help="Checkpoint directory",
    )
    parser.add_argument(
        "--checkpoint-freq", type=int, default=100, help="Checkpoint frequency"
    )
    parser.add_argument("--print-freq", type=int, default=10, help="Print frequency")

    args = parser.parse_args()

    # Validate RLlib availability
    if not RLLIB_AVAILABLE:
        print("Error: Ray RLlib is required for this script.")
        print("Install with: pip install ray[rllib]")
        return

    # Start training
    results = train_mappo(args)

    print("\nTraining completed successfully!")
    print(f"Results saved to: {args.checkpoint_dir}")
    print("\nTo visualize training progress:")
    print(f"  tensorboard --logdir {args.checkpoint_dir}")


if __name__ == "__main__":
    main()
