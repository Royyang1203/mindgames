"""
Example of training an RL agent on Colonel Blotto using Stable-Baselines3

This script demonstrates how to train a PPO agent on the Colonel Blotto environment.
"""

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy

from envs.blotto import ColonelBlottoGymEnv


def create_blotto_env(**kwargs):
    """Create a Colonel Blotto environment with default parameters."""
    return ColonelBlottoGymEnv(**kwargs)


def train_ppo_agent():
    """Train a PPO agent on Colonel Blotto."""
    print("Training PPO agent on Colonel Blotto...")
    print("=" * 50)

    # Environment configuration
    env_config = {
        "num_fields": 3,
        "num_total_units": 20,
        "num_rounds": 10,
        "opponent_policy": "random",  # Train against random opponent first
    }

    # Create vectorized environment for training
    env = make_vec_env(
        lambda: create_blotto_env(**env_config),
        n_envs=4,  # Use 4 parallel environments
        seed=42,
    )

    # Create evaluation environment
    eval_env = create_blotto_env(**env_config)

    # Create PPO agent
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        tensorboard_log="./tensorboard_logs/",
    )

    # Setup evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/",
        log_path="./logs/",
        eval_freq=10000,
        deterministic=True,
        render=False,
    )

    # Train the agent
    print("Starting training...")
    model.learn(total_timesteps=100000, callback=eval_callback, progress_bar=True)

    # Save the final model
    model.save("blotto_ppo_final")
    print("Training completed! Model saved as 'blotto_ppo_final'")

    return model, eval_env


def evaluate_agent(model, eval_env, n_eval_episodes=10):
    """Evaluate the trained agent."""
    print("\nEvaluating trained agent...")
    print("=" * 30)

    mean_reward, std_reward = evaluate_policy(
        model, eval_env, n_eval_episodes=n_eval_episodes, deterministic=True
    )

    print(f"Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")

    # Play a few games to see the agent's behavior
    print("\nSample games:")
    for i in range(3):
        obs, _ = eval_env.reset()
        total_reward = 0
        game_actions = []

        while True:
            action, _ = model.predict(obs, deterministic=True)
            game_actions.append(action.copy())
            obs, reward, terminated, truncated, info = eval_env.step(action)
            total_reward += reward

            if terminated or truncated:
                break

        print(
            f"Game {i + 1}: Reward = {total_reward:.2f}, "
            f"Final Score = {info['player_score']}-{info['opponent_score']}, "
            f"Winner = {info['winner']}"
        )
        print(f"  Sample actions: {game_actions[:3]}...")  # Show first 3 actions

    return mean_reward, std_reward


def compare_policies():
    """Compare the trained agent against different opponent policies."""
    print("\nComparing against different opponent policies...")
    print("=" * 50)

    # Load the trained model
    try:
        model = PPO.load("blotto_ppo_final")
    except FileNotFoundError:
        print("No trained model found. Please run training first.")
        return

    opponent_policies = ["random", "uniform", "greedy"]
    results = {}

    for policy in opponent_policies:
        print(f"\nTesting against {policy} opponent:")
        env = create_blotto_env(
            num_fields=3, num_total_units=20, num_rounds=10, opponent_policy=policy
        )

        mean_reward, std_reward = evaluate_policy(
            model, env, n_eval_episodes=20, deterministic=True
        )
        results[policy] = (mean_reward, std_reward)
        print(f"  Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")

    print("\nSummary:")
    for policy, (mean, std) in results.items():
        print(f"  vs {policy}: {mean:.2f} +/- {std:.2f}")


def demo_self_play_training():
    """Demonstrate self-play training setup."""
    print("\nSelf-Play Training Demo (conceptual)...")
    print("=" * 40)

    from envs.blotto import ColonelBlottoSelfPlayEnv

    # Note: This is a simplified example. Full self-play would require
    # more sophisticated opponent management and training procedures.

    env = ColonelBlottoSelfPlayEnv(num_fields=3, num_total_units=20, num_rounds=5)

    print("Self-play environment created.")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")

    # Simple demonstration of alternating players
    obs, _ = env.reset()
    print(f"Initial observation: {obs}")
    print(f"Current player: {int(obs[3])}")

    for step in range(6):
        # In real self-play, you'd use the same model for both players
        # or maintain separate models that learn from each other
        action = env.action_space.sample()  # Random action for demo
        obs, reward, terminated, truncated, info = env.step(action)

        current_player = int(obs[3])
        print(
            f"Step {step + 1}: Player {1 - current_player} played, reward={reward:.1f}, next player={current_player}"
        )

        if terminated or truncated:
            print(f"Game ended! Winner: {info.get('winner', 'unknown')}")
            break

    print("Self-play demo completed.")


def main():
    """Main function to run the RL training example."""
    print("Colonel Blotto RL Training Example")
    print("=" * 60)

    import argparse

    parser = argparse.ArgumentParser(
        description="Train and evaluate RL agents on Colonel Blotto"
    )
    parser.add_argument(
        "--mode",
        choices=["train", "evaluate", "compare", "selfplay"],
        default="train",
        help="Mode to run",
    )
    parser.add_argument(
        "--timesteps", type=int, default=100000, help="Number of training timesteps"
    )

    args = parser.parse_args()

    if args.mode == "train":
        model, eval_env = train_ppo_agent()
        evaluate_agent(model, eval_env)
    elif args.mode == "evaluate":
        try:
            model = PPO.load("blotto_ppo_final")
            eval_env = create_blotto_env(
                num_fields=3,
                num_total_units=20,
                num_rounds=10,
                opponent_policy="random",
            )
            evaluate_agent(model, eval_env)
        except FileNotFoundError:
            print("No trained model found. Please run training first.")
    elif args.mode == "compare":
        compare_policies()
    elif args.mode == "selfplay":
        demo_self_play_training()


if __name__ == "__main__":
    main()
