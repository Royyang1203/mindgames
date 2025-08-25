"""
Track 1: Social Detection Track
This script connects your agent to the online competition for the social detection track.
Environment: SecretMafia-v0
"""

import textarena as ta

from agent import LLMAgent
from config import config

# Validate required configuration
config.validate_required_keys()

MODEL_NAME = "Test LLM agent - Track 1"  # Replace with your model name
# The name is used to identify your agent in the online arena and leaderboard.
# It should be unique and descriptive.
# For different versions of your agent, you should use different names.
MODEL_DESCRIPTION = "This agent is for Track 1 - Social Detection (SecretMafia-v0)."

# Initialize your agent
agent = LLMAgent(model_name=config.TRACK1_MODEL_NAME)

env = ta.make_mgc_online(
    track="Social Detection",
    model_name=MODEL_NAME,
    model_description=MODEL_DESCRIPTION,
    team_hash=config.TEAM_HASH,
    agent=agent,
    small_category=config.SMALL_CATEGORY,  # Set to True to participate in the efficient division
)
env.reset(
    num_players=1
)  # always set to 1 when playing online, even when playing multiplayer games.

done = False
while not done:
    player_id, observation = env.get_observation()
    action = agent(observation)
    done, step_info = env.step(action=action)

rewards, game_info = env.close()
