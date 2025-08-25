"""
Multi-Agent Reinforcement Learning Training Example for Colonel Blotto

This script demonstrates how to train MARL agents on the Colonel Blotto environment
using different approaches and frameworks.
"""

import random

import numpy as np

from envs.marl_blotto import SimultaneousBlottoEnv


class SimpleMAAgent:
    """
    Simple multi-agent learning algorithm for demonstration.

    This is a basic implementation for educational purposes.
    In practice, you would use sophisticated MARL algorithms.
    """

    def __init__(
        self, agent_id: str, action_space_size: int, learning_rate: float = 0.1
    ):
        self.agent_id = agent_id
        self.action_space_size = action_space_size
        self.learning_rate = learning_rate

        # Simple Q-table approximation (state -> action values)
        # In reality, you'd use neural networks for complex state spaces
        self.policy_weights = np.random.normal(
            0, 0.1, (6, action_space_size)
        )  # 6 = obs_size
        self.experience_buffer = []

    def get_action(self, observation: np.ndarray, epsilon: float = 0.1) -> np.ndarray:
        """Get action using epsilon-greedy policy."""
        if random.random() < epsilon:
            # Random action
            return np.random.multinomial(20, np.ones(3) / 3)
        else:
            # Policy-based action (simplified)
            # In practice, this would be much more sophisticated
            action_scores = np.dot(observation, self.policy_weights)

            # Convert scores to allocation probabilities
            probs = np.exp(action_scores) / np.sum(np.exp(action_scores))
            probs = np.clip(probs, 0.01, 0.99)  # Ensure valid probabilities
            probs = probs / np.sum(probs)

            return np.random.multinomial(20, probs)

    def update(self, observation: np.ndarray, action: np.ndarray, reward: float):
        """Update policy based on experience (simplified)."""
        # This is a very basic update rule for demonstration
        # Real MARL algorithms would be much more sophisticated

        # Store experience
        self.experience_buffer.append((observation, action, reward))

        # Simple gradient-like update
        if len(self.experience_buffer) > 10:  # Update after collecting some experience
            recent_reward = np.mean([exp[2] for exp in self.experience_buffer[-10:]])

            # Update policy weights based on recent performance
            for obs, act, rew in self.experience_buffer[-5:]:
                # Simplified policy gradient-like update
                update_direction = (
                    obs.reshape(-1, 1) * (rew - recent_reward) * self.learning_rate
                )
                self.policy_weights += update_direction * 0.01  # Small update


def train_simple_ma_agents():
    """Train simple multi-agent learning agents."""
    print("Training Simple Multi-Agent Learning Agents...")
    print("=" * 60)

    # Create environment
    env = SimultaneousBlottoEnv(num_fields=3, num_total_units=20, num_rounds=10)

    # Create agents
    agents = {
        "player_0": SimpleMAAgent("player_0", 3),
        "player_1": SimpleMAAgent("player_1", 3),
    }

    # Training parameters
    num_episodes = 100
    epsilon_start = 0.9
    epsilon_end = 0.1
    epsilon_decay = 0.995

    episode_rewards = {"player_0": [], "player_1": []}
    win_rates = {"player_0": [], "player_1": []}

    print(f"Starting training for {num_episodes} episodes...")

    for episode in range(num_episodes):
        epsilon = max(epsilon_end, epsilon_start * (epsilon_decay**episode))

        observations, info = env.reset()
        episode_reward = {"player_0": 0.0, "player_1": 0.0}

        while not env.game_over:
            # Get actions from both agents
            actions = {}
            for agent_id in env.agents:
                agent = agents[agent_id]
                actions[agent_id] = agent.get_action(observations[agent_id], epsilon)

            # Execute step
            new_observations, rewards, terminated, truncated, info = env.step(actions)

            # Update agents
            for agent_id in env.agents:
                agent = agents[agent_id]
                agent.update(
                    observations[agent_id], actions[agent_id], rewards[agent_id]
                )
                episode_reward[agent_id] += rewards[agent_id]

            observations = new_observations

            if all(terminated.values()):
                break

        # Record episode results
        for agent_id in env.agents:
            episode_rewards[agent_id].append(episode_reward[agent_id])

        # Calculate win rates (last 20 episodes)
        if episode >= 19:
            for agent_id in env.agents:
                recent_rewards = episode_rewards[agent_id][-20:]
                win_rate = sum(1 for r in recent_rewards if r > 0) / len(recent_rewards)
                win_rates[agent_id].append(win_rate)

        # Print progress
        if (episode + 1) % 20 == 0:
            print(f"Episode {episode + 1}:")
            print(f"  Epsilon: {epsilon:.3f}")
            print(
                f"  Recent avg rewards: {[np.mean(episode_rewards[aid][-20:]) for aid in env.agents]}"
            )
            if win_rates["player_0"]:
                print(
                    f"  Recent win rates: {[win_rates[aid][-1] for aid in env.agents]}"
                )
            print(f"  Last game winner: {info['winner']}")

    print("\nTraining completed!")

    # Final evaluation
    print("\nFinal Evaluation (10 games with no exploration):")
    eval_wins = {"player_0": 0, "player_1": 0, "tie": 0}

    for eval_game in range(10):
        observations, info = env.reset()

        while not env.game_over:
            actions = {}
            for agent_id in env.agents:
                agent = agents[agent_id]
                actions[agent_id] = agent.get_action(
                    observations[agent_id], epsilon=0.0
                )  # No exploration

            observations, rewards, terminated, truncated, info = env.step(actions)

            if all(terminated.values()):
                eval_wins[info["winner"]] += 1
                break

    print(f"Evaluation results: {eval_wins}")

    return agents, episode_rewards, win_rates


def demonstrate_strategy_evolution():
    """Demonstrate how strategies evolve during training."""
    print("\n\nDemonstrating Strategy Evolution...")
    print("=" * 50)

    env = SimultaneousBlottoEnv(
        num_fields=3, num_total_units=20, num_rounds=5, render_mode="human"
    )

    # Create agents with different initial strategies
    class FixedStrategyAgent:
        def __init__(self, strategy_name, allocation):
            self.strategy_name = strategy_name
            self.allocation = allocation

        def get_action(self, observation, epsilon=0.0):
            return self.allocation.copy()

    # Different strategy types
    strategies = {
        "Uniform": np.array([7, 7, 6]),
        "Aggressive": np.array([12, 4, 4]),
        "Defensive": np.array([5, 5, 10]),
        "Random": None,  # Will be generated randomly
    }

    print("Testing different strategies against each other:")

    for strategy1_name, allocation1 in strategies.items():
        for strategy2_name, allocation2 in strategies.items():
            if strategy1_name >= strategy2_name:  # Avoid duplicate comparisons
                continue

            print(f"\n{strategy1_name} vs {strategy2_name}:")

            wins = {"player_0": 0, "player_1": 0, "tie": 0}

            for game in range(5):  # Play 5 games
                observations, info = env.reset()

                while not env.game_over:
                    actions = {}

                    # Player 0 uses strategy1
                    if allocation1 is not None:
                        actions["player_0"] = allocation1.copy()
                    else:
                        actions["player_0"] = np.random.multinomial(20, np.ones(3) / 3)

                    # Player 1 uses strategy2
                    if allocation2 is not None:
                        actions["player_1"] = allocation2.copy()
                    else:
                        actions["player_1"] = np.random.multinomial(20, np.ones(3) / 3)

                    observations, rewards, terminated, truncated, info = env.step(
                        actions
                    )

                    if all(terminated.values()):
                        wins[info["winner"]] += 1
                        break

            print(f"  Results: {wins}")
            win_rate_0 = wins["player_0"] / 5
            win_rate_1 = wins["player_1"] / 5
            print(f"  {strategy1_name} win rate: {win_rate_0:.1%}")
            print(f"  {strategy2_name} win rate: {win_rate_1:.1%}")


def integration_with_rllib_example():
    """
    Example of how to integrate with Ray RLlib (conceptual).

    Note: This is pseudocode to show the integration pattern.
    You would need to install Ray and RLlib to run this.
    """
    print("\n\nRLlib Integration Example (Conceptual)...")
    print("=" * 50)

    print("To integrate with Ray RLlib, you would:")
    print("""
1. Install Ray RLlib:
   pip install ray[rllib]

2. Create an RLlib-compatible environment:
   
   from ray.rllib.env.multi_agent_env import MultiAgentEnv
   
   class RLlibBlottoEnv(MultiAgentEnv):
       def __init__(self, config):
           self.env = SimultaneousBlottoEnv(**config)
           
       def reset(self):
           obs, info = self.env.reset()
           return obs
           
       def step(self, actions):
           obs, rewards, terminated, truncated, info = self.env.step(actions)
           dones = terminated  # RLlib uses 'dones' instead of 'terminated'
           return obs, rewards, dones, info

3. Configure and train:
   
   import ray
   from ray.rllib.algorithms.ppo import PPO
   
   ray.init()
   
   config = {
       "env": RLlibBlottoEnv,
       "env_config": {"num_fields": 3, "num_total_units": 20},
       "multiagent": {
           "policies": {
               "policy_1": (None, env.observation_space, env.action_space, {}),
           },
           "policy_mapping_fn": lambda agent_id: "policy_1",
       },
   }
   
   trainer = PPO(config=config)
   
   for i in range(1000):
       result = trainer.train()
       if i % 100 == 0:
           print(f"Iteration {i}: reward = {result['episode_reward_mean']}")

4. The environment is also compatible with other MARL frameworks like:
   - OpenAI Gym's MultiAgent environments
   - PettingZoo
   - SMAC (StarCraft Multi-Agent Challenge) style environments
""")


def main():
    """Main function to run MARL training examples."""
    print("Colonel Blotto MARL Training Examples")
    print("=" * 70)

    import argparse

    parser = argparse.ArgumentParser(
        description="MARL training examples for Colonel Blotto"
    )
    parser.add_argument(
        "--mode",
        choices=["train", "strategies", "integration"],
        default="train",
        help="Mode to run",
    )

    args = parser.parse_args()

    if args.mode == "train":
        agents, rewards, win_rates = train_simple_ma_agents()
        print("\nTraining completed successfully!")

    elif args.mode == "strategies":
        demonstrate_strategy_evolution()

    elif args.mode == "integration":
        integration_with_rllib_example()


if __name__ == "__main__":
    main()
