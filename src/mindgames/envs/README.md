# Colonel Blotto Gymnasium Environment

This module provides a Gymnasium-compliant implementation of the Colonel Blotto game for reinforcement learning research.

## Game Description

Colonel Blotto is a strategic resource allocation game where two players compete by allocating a fixed number of units across multiple fields. The player who allocates more units to a field wins that field, and the player who wins the majority of fields wins the round. The game continues for multiple rounds.

## Environment Classes

### `SimultaneousBlottoEnv` (MARL Environment) 🆕

**Recommended for most use cases** - A true multi-agent environment where both players act simultaneously.

**Parameters:**
- `num_fields` (int): Number of fields to allocate units to (default: 3)
- `num_total_units` (int): Total units each player can allocate per round (default: 20)
- `num_rounds` (int): Maximum number of rounds in a game (default: 10)
- `render_mode` (str): Rendering mode - 'human', 'ansi', or None (default: None)

**Action Space:** `MultiDiscrete([num_total_units + 1] * num_fields)` (same for both players)

**Observation Space:** `Box(shape=(6,), dtype=float32)` for default 3-field game
- `[current_round, own_score, opponent_score, opponent_last_field_0, opponent_last_field_1, opponent_last_field_2]`

**Step Function:**
```python
actions = {"player_0": action0, "player_1": action1}
observations, rewards, terminated, truncated, info = env.step(actions)
```

**Rewards:** Dictionary with rewards for both players
- `{"player_0": reward0, "player_1": reward1}`
- Rewards are from each player's perspective (zero-sum game)

### `ColonelBlottoGymEnv`

The main single-agent environment where an RL agent plays against a configurable AI opponent.

**Parameters:**
- `num_fields` (int): Number of fields to allocate units to (default: 3)
- `num_total_units` (int): Total units each player can allocate per round (default: 20)
- `num_rounds` (int): Maximum number of rounds in a game (default: 10)
- `opponent_policy` (str): AI opponent strategy - 'random', 'uniform', or 'greedy' (default: 'random')
- `render_mode` (str): Rendering mode - 'human', 'ansi', or None (default: None)

**Action Space:** `MultiDiscrete([num_total_units + 1] * num_fields)`
- Each element represents units allocated to a field (0 to num_total_units)
- Total allocation is automatically constrained to not exceed num_total_units

**Observation Space:** `Box(shape=(7,), dtype=float32)` for default 3-field game
- `[current_round, player_score, opponent_score, opponent_last_field_0, opponent_last_field_1, opponent_last_field_2, units_available]`

**Rewards:**
- +1.0 for winning a round
- -1.0 for losing a round
- 0.0 for tie rounds
- Small additional reward (+/-0.1 per field) for field wins/losses

### `ColonelBlottoSelfPlayEnv`

Extended environment for self-play training where two RL agents can play against each other.

**Additional Features:**
- Alternates between players each step
- Observation includes current player indicator
- Suitable for self-play algorithms and multi-agent training

## Usage Examples

### MARL Environment (Recommended)

```python
import numpy as np
from envs.marl_blotto import SimultaneousBlottoEnv

# Create MARL environment
env = SimultaneousBlottoEnv(
    num_fields=3,
    num_total_units=20,
    num_rounds=10
)

# Reset environment
observations, info = env.reset()

# Take simultaneous actions
for _ in range(100):
    actions = {
        "player_0": np.random.multinomial(20, np.ones(3) / 3),
        "player_1": np.random.multinomial(20, np.ones(3) / 3)
    }
    observations, rewards, terminated, truncated, info = env.step(actions)
    
    if all(terminated.values()):
        observations, info = env.reset()
```

### Single Agent Environment

```python
import numpy as np
from envs.blotto import ColonelBlottoGymEnv

# Create environment
env = ColonelBlottoGymEnv(
    num_fields=3,
    num_total_units=20,
    num_rounds=10,
    opponent_policy='random'
)

# Reset environment
observation, info = env.reset()

# Take actions
for _ in range(100):
    # Random action: allocate units randomly across fields
    action = np.random.multinomial(20, np.ones(3) / 3)
    observation, reward, terminated, truncated, info = env.step(action)
    
    if terminated or truncated:
        observation, info = env.reset()
```

### Training with Stable-Baselines3

```python
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from envs.blotto import ColonelBlottoGymEnv

# Create vectorized environment
env = make_vec_env(
    lambda: ColonelBlottoGymEnv(opponent_policy='random'),
    n_envs=4
)

# Create and train PPO agent
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100000)

# Save model
model.save("blotto_agent")
```

### Self-Play Training

```python
from envs.blotto import ColonelBlottoSelfPlayEnv

# Create self-play environment
env = ColonelBlottoSelfPlayEnv(num_fields=3, num_total_units=20)

observation, info = env.reset()

# Simulate alternating players
while True:
    current_player = int(observation[3])  # Player indicator in observation
    
    # Use same model for both players or separate models
    action = model.predict(observation)[0]
    observation, reward, terminated, truncated, info = env.step(action)
    
    if terminated or truncated:
        break
```

## Opponent Policies

- **'random'**: Randomly allocates units across fields
- **'uniform'**: Distributes units evenly across all fields  
- **'greedy'**: Concentrates all units on a single randomly chosen field

## Files

- `marl_blotto.py`: **MARL environment implementation (recommended)**
- `blotto.py`: Single-agent and self-play environment implementations
- `test_marl_blotto.py`: MARL environment test suite
- `marl_training_example.py`: MARL training examples and integration guides
- `rl_training_example.py`: Single-agent training script with Stable-Baselines3

## Testing

Run the test suite to verify the environment:

```bash
# Test MARL environment (recommended)
python src/test_marl_blotto.py

# Test single-agent environments
python src/rl_training_example.py --mode evaluate
```

MARL tests include:
- Simultaneous action processing
- Multi-agent reward systems
- Action validation
- Strategy comparison
- Framework integration examples

## Advanced Usage

### Custom Reward Functions

You can extend the environment to implement custom reward functions by overriding the `_resolve_battle` method:

```python
class CustomBlottoEnv(ColonelBlottoGymEnv):
    def _resolve_battle(self, player_allocation, opponent_allocation):
        # Custom reward logic
        player_wins, opponent_wins, ties = self._count_field_wins(
            player_allocation, opponent_allocation
        )
        
        # Example: Exponential rewards based on field advantage
        field_advantage = player_wins - opponent_wins
        return np.tanh(field_advantage)  # Smooth reward between -1 and 1
```

### Multi-Field Configurations

The environment supports 2-10 fields. Larger field counts create more complex strategy spaces:

```python
# More complex game with 5 fields and 50 units
env = ColonelBlottoGymEnv(
    num_fields=5,
    num_total_units=50,
    num_rounds=20
)
```

## Research Applications

This environment is suitable for research in:
- Resource allocation strategies
- Game theory and Nash equilibria
- Multi-agent reinforcement learning
- Self-play algorithms
- Strategic decision making under constraints
