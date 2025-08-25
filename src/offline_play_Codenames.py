"""
This script allows you to play against a fixed model.
You (human player) will be player 0, and the AI model will be player 1.
"""

import textarena as ta

from agent import HumanAgent
from config import config

# Validate required configuration
config.validate_required_keys()

# initialize the agents
agents = {
    0: HumanAgent(),
    1: ta.agents.OpenRouterAgent(model_name=config.DEFAULT_MODEL_NAME),
    2: ta.agents.OpenRouterAgent(model_name=config.DEFAULT_MODEL_NAME),
    3: ta.agents.OpenRouterAgent(model_name=config.DEFAULT_MODEL_NAME),
}

# initialize the environment
env = ta.make(env_id="Codenames-v0")
env.reset(num_players=len(agents))

# main game loop
done = False
while not done:
    player_id, observation = env.get_observation()
    action = agents[player_id](observation)
    done, step_info = env.step(action=action)
rewards, game_info = env.close()

print(f"Rewards: {rewards}")
print(f"Game Info: {game_info}")
