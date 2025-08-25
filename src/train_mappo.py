"""
MAPPO Training for Colonel Blotto MARL Environment

This script demonstrates how to train MAPPO agents using different frameworks
on the Colonel Blotto environment.
"""

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from envs.marl_blotto import SimultaneousBlottoEnv


class ActorCritic(nn.Module):
    """Simple Actor-Critic network for MAPPO."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()

        # Shared feature extraction
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Actor head - outputs logits for each field allocation
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, action_dim), nn.Softmax(dim=-1)
        )

        # Critic head - outputs state value
        self.critic = nn.Sequential(nn.Linear(hidden_dim, 1))

    def forward(self, obs):
        features = self.shared(obs)
        action_probs = self.actor(features)
        value = self.critic(features)
        return action_probs, value

    def get_action(self, obs, deterministic=False):
        """Get action using the policy."""
        with torch.no_grad():
            action_probs, value = self.forward(obs)

            if deterministic:
                # For evaluation, use the most likely allocation
                allocation_probs = action_probs.numpy()
            else:
                # Sample from the policy
                allocation_probs = action_probs.numpy()

            # Convert probabilities to unit allocation
            # Ensure probabilities sum to 1 and are valid
            allocation_probs = np.clip(allocation_probs, 1e-6, 1.0)
            allocation_probs = allocation_probs / np.sum(allocation_probs)

            # Sample allocation using multinomial distribution
            allocation = np.random.multinomial(20, allocation_probs)

            return allocation, torch.log(action_probs), value


class MAPPOTrainer:
    """MAPPO trainer for Colonel Blotto."""

    def __init__(
        self,
        env: SimultaneousBlottoEnv,
        lr: float = 3e-4,
        gamma: float = 0.99,
        eps_clip: float = 0.2,
        k_epochs: int = 4,
        hidden_dim: int = 64,
    ):
        self.env = env
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs

        # Create networks for both agents
        obs_dim = env.observation_space.shape[0]
        action_dim = env.num_fields

        self.agents = {}
        self.optimizers = {}

        for agent_id in env.agents:
            self.agents[agent_id] = ActorCritic(obs_dim, action_dim, hidden_dim)
            self.optimizers[agent_id] = optim.Adam(
                self.agents[agent_id].parameters(), lr=lr
            )

        # Experience buffer
        self.buffer = {agent_id: [] for agent_id in env.agents}

    def collect_experience(self, num_episodes: int = 10):
        """Collect experience by running episodes."""
        for episode in range(num_episodes):
            observations, info = self.env.reset()
            episode_data = {agent_id: [] for agent_id in self.env.agents}

            while not self.env.game_over:
                actions = {}
                log_probs = {}
                values = {}

                # Get actions from both agents
                for agent_id in self.env.agents:
                    obs_tensor = torch.FloatTensor(observations[agent_id]).unsqueeze(0)
                    action, log_prob, value = self.agents[agent_id].get_action(
                        obs_tensor
                    )

                    actions[agent_id] = action
                    log_probs[agent_id] = log_prob
                    values[agent_id] = value

                # Execute step
                next_observations, rewards, terminated, truncated, info = self.env.step(
                    actions
                )

                # Store experience
                for agent_id in self.env.agents:
                    episode_data[agent_id].append(
                        {
                            "obs": observations[agent_id],
                            "action": actions[agent_id],
                            "log_prob": log_probs[agent_id],
                            "value": values[agent_id],
                            "reward": rewards[agent_id],
                            "done": terminated[agent_id],
                        }
                    )

                observations = next_observations

                if all(terminated.values()):
                    break

            # Process episode data and add to buffer
            for agent_id in self.env.agents:
                self._process_episode(agent_id, episode_data[agent_id])

    def _process_episode(self, agent_id: str, episode_data: List[Dict]):
        """Process episode data and compute returns."""
        if not episode_data:
            return

        # Compute discounted returns
        returns = []
        discounted_reward = 0

        for step_data in reversed(episode_data):
            if step_data["done"]:
                discounted_reward = 0
            discounted_reward = step_data["reward"] + self.gamma * discounted_reward
            returns.insert(0, discounted_reward)

        # Add to buffer
        for i, step_data in enumerate(episode_data):
            step_data["return"] = returns[i]
            self.buffer[agent_id].append(step_data)

    def update_policy(self):
        """Update policy using PPO."""
        for agent_id in self.env.agents:
            if len(self.buffer[agent_id]) < 32:  # Minimum batch size
                continue

            # Convert buffer to tensors
            batch_data = self.buffer[agent_id]

            obs_batch = torch.FloatTensor([d["obs"] for d in batch_data])
            action_batch = torch.LongTensor([d["action"] for d in batch_data])
            old_log_probs = torch.cat([d["log_prob"] for d in batch_data])
            returns = torch.FloatTensor([d["return"] for d in batch_data])
            old_values = torch.cat([d["value"] for d in batch_data])

            # Normalize returns
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
            advantages = returns - old_values.squeeze()

            # PPO update
            for _ in range(self.k_epochs):
                # Get current policy
                action_probs, values = self.agents[agent_id](obs_batch)

                # Calculate ratio
                # Note: This is simplified - in practice you'd need proper action probability calculation
                new_log_probs = torch.log(action_probs + 1e-8)
                ratio = torch.exp(new_log_probs.sum(dim=1) - old_log_probs.sum(dim=1))

                # PPO loss
                surr1 = ratio * advantages
                surr2 = (
                    torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip)
                    * advantages
                )
                actor_loss = -torch.min(surr1, surr2).mean()

                # Critic loss
                critic_loss = nn.MSELoss()(values.squeeze(), returns)

                # Total loss
                loss = actor_loss + 0.5 * critic_loss

                # Update
                self.optimizers[agent_id].zero_grad()
                loss.backward()
                self.optimizers[agent_id].step()

        # Clear buffer
        self.buffer = {agent_id: [] for agent_id in self.env.agents}

    def train(self, num_iterations: int = 100, episodes_per_iter: int = 10):
        """Main training loop."""
        print(f"Starting MAPPO training for {num_iterations} iterations...")

        episode_rewards = {agent_id: [] for agent_id in self.env.agents}
        win_rates = {agent_id: [] for agent_id in self.env.agents}

        for iteration in range(num_iterations):
            # Collect experience
            self.collect_experience(episodes_per_iter)

            # Update policy
            self.update_policy()

            # Evaluate
            if iteration % 10 == 0:
                eval_rewards, eval_wins = self.evaluate(num_games=10)

                for agent_id in self.env.agents:
                    episode_rewards[agent_id].extend(eval_rewards[agent_id])
                    win_rates[agent_id].append(eval_wins[agent_id])

                print(f"Iteration {iteration}:")
                print(
                    f"  Average rewards: {[np.mean(eval_rewards[aid]) for aid in self.env.agents]}"
                )
                print(f"  Win rates: {[eval_wins[aid] for aid in self.env.agents]}")

        return episode_rewards, win_rates

    def evaluate(self, num_games: int = 10):
        """Evaluate current policy."""
        game_rewards = {agent_id: [] for agent_id in self.env.agents}
        wins = {agent_id: 0 for agent_id in self.env.agents}
        ties = 0

        for game in range(num_games):
            observations, info = self.env.reset()
            episode_rewards = {agent_id: 0 for agent_id in self.env.agents}

            while not self.env.game_over:
                actions = {}

                for agent_id in self.env.agents:
                    obs_tensor = torch.FloatTensor(observations[agent_id]).unsqueeze(0)
                    action, _, _ = self.agents[agent_id].get_action(
                        obs_tensor, deterministic=True
                    )
                    actions[agent_id] = action

                observations, rewards, terminated, truncated, info = self.env.step(
                    actions
                )

                for agent_id in self.env.agents:
                    episode_rewards[agent_id] += rewards[agent_id]

                if all(terminated.values()):
                    break

            # Record results
            for agent_id in self.env.agents:
                game_rewards[agent_id].append(episode_rewards[agent_id])

            if info["winner"] == "tie":
                ties += 1
            else:
                wins[info["winner"]] += 1

        # Calculate win rates
        win_rates = {
            agent_id: wins[agent_id] / num_games for agent_id in self.env.agents
        }
        win_rates["tie"] = ties / num_games

        return game_rewards, win_rates


def train_with_rllib():
    """
    Example of training with Ray RLlib (requires installation).

    pip install ray[rllib]
    """
    print("RLlib MAPPO Training Example")
    print("=" * 40)

    print("""
To train with Ray RLlib, create this script:

```python
import ray
from ray.rllib.algorithms.ppo import PPO
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from envs.marl_blotto import SimultaneousBlottoEnv

class RLlibBlottoEnv(MultiAgentEnv):
    def __init__(self, config=None):
        config = config or {}
        self.env = SimultaneousBlottoEnv(**config)
        
    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return obs, info
        
    def step(self, actions):
        obs, rewards, terminated, truncated, info = self.env.step(actions)
        # RLlib expects 'dones' instead of 'terminated'
        dones = terminated
        dones['__all__'] = all(terminated.values())
        return obs, rewards, dones, info

# Initialize Ray
ray.init()

# Configure MAPPO
config = {
    "env": RLlibBlottoEnv,
    "env_config": {"num_fields": 3, "num_total_units": 20, "num_rounds": 10},
    "framework": "torch",
    "num_workers": 4,
    "train_batch_size": 4000,
    "sgd_minibatch_size": 128,
    "num_sgd_iter": 10,
    "lr": 3e-4,
    "gamma": 0.99,
    "lambda": 0.95,
    "clip_param": 0.2,
    "multiagent": {
        "policies": {
            "shared_policy": (None, env.observation_space, env.action_space, {})
        },
        "policy_mapping_fn": lambda agent_id: "shared_policy",
    },
}

# Create trainer
trainer = PPO(config=config)

# Training loop
for i in range(1000):
    result = trainer.train()
    
    if i % 100 == 0:
        print(f"Iteration {i}: reward = {result['episode_reward_mean']}")
        
    if i % 500 == 0:
        checkpoint = trainer.save()
        print(f"Checkpoint saved at {checkpoint}")

# Cleanup
ray.shutdown()
```

Run with: python train_rllib_mappo.py
""")


def train_with_stable_baselines3():
    """
    Example using Stable-Baselines3 with PettingZoo wrapper.

    pip install stable-baselines3 pettingzoo supersuit
    """
    print("Stable-Baselines3 MAPPO Training Example")
    print("=" * 45)

    print("""
To use with Stable-Baselines3, you need to create a PettingZoo wrapper:

```python
from pettingzoo import ParallelEnv
from envs.marl_blotto import SimultaneousBlottoEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import supersuit as ss

class PettingZooBlottoEnv(ParallelEnv):
    def __init__(self, **kwargs):
        self.env = SimultaneousBlottoEnv(**kwargs)
        self.possible_agents = self.env.agents
        self.agents = self.possible_agents[:]
        
        # Define spaces
        self._observation_spaces = {
            agent: self.env.observation_space for agent in self.agents
        }
        self._action_spaces = {
            agent: self.env.action_space for agent in self.agents
        }
    
    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.agents = self.possible_agents[:]
        return obs, {agent: {} for agent in self.agents}
    
    def step(self, actions):
        obs, rewards, terminated, truncated, info = self.env.step(actions)
        
        # Remove terminated agents
        for agent in list(self.agents):
            if terminated[agent]:
                self.agents.remove(agent)
        
        return obs, rewards, terminated, truncated, {agent: {} for agent in self.possible_agents}
    
    @property
    def observation_spaces(self):
        return self._observation_spaces
    
    @property
    def action_spaces(self):
        return self._action_spaces

# Create environment
env = PettingZooBlottoEnv()

# Convert to single-agent format for SB3
env = ss.pettingzoo_env_to_vec_env_v1(env)
env = ss.concat_vec_envs_v1(env, 8, num_cpus=2, base_class='stable_baselines3')

# Train with PPO
model = PPO("MlpPolicy", env, verbose=1, learning_rate=3e-4, n_steps=2048)
model.learn(total_timesteps=100000)

# Save model
model.save("mappo_blotto")
```

Run with: python train_sb3_mappo.py
""")


def main():
    """Main training function."""
    print("Colonel Blotto MAPPO Training")
    print("=" * 50)

    import argparse

    parser = argparse.ArgumentParser(description="MAPPO training for Colonel Blotto")
    parser.add_argument(
        "--method",
        choices=["simple", "rllib", "sb3"],
        default="simple",
        help="Training method",
    )
    parser.add_argument(
        "--iterations", type=int, default=100, help="Number of training iterations"
    )

    args = parser.parse_args()

    if args.method == "simple":
        # Simple PyTorch implementation
        env = SimultaneousBlottoEnv(num_fields=3, num_total_units=20, num_rounds=10)
        trainer = MAPPOTrainer(env)

        print("Training with simple PyTorch MAPPO implementation...")
        episode_rewards, win_rates = trainer.train(args.iterations)

        print("\nTraining completed!")
        print("Final evaluation:")
        final_rewards, final_wins = trainer.evaluate(20)
        print(f"Final win rates: {final_wins}")

    elif args.method == "rllib":
        train_with_rllib()

    elif args.method == "sb3":
        train_with_stable_baselines3()


if __name__ == "__main__":
    main()
