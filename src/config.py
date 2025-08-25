"""
Configuration management for the MindGames project.
Loads environment variables from .env file and provides centralized access to configuration.
"""

import os

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Config:
    """Configuration class for managing environment variables."""

    # API Keys
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

    # Team Configuration
    TEAM_HASH = os.getenv("TEAM_HASH", "MG25-XXXXXXXXXX")

    # Model Configuration
    DEFAULT_MODEL_NAME = os.getenv(
        "DEFAULT_MODEL_NAME", "google/gemini-2.0-flash-lite-001"
    )
    TRACK1_MODEL_NAME = os.getenv("TRACK1_MODEL_NAME", "Qwen/Qwen3-4B")

    # Competition Settings
    SMALL_CATEGORY = os.getenv("SMALL_CATEGORY", "False").lower() == "true"

    # Optional API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

    @classmethod
    def validate_required_keys(cls):
        """Validate that required API keys are set."""
        if not cls.OPENROUTER_API_KEY:
            raise ValueError(
                "OPENROUTER_API_KEY not found. Please set it in your .env file. "
                "You can get one from https://openrouter.ai/"
            )

        if cls.TEAM_HASH == "MG25-XXXXXXXXXX":
            print(
                "Warning: Using default team hash. Please set your actual TEAM_HASH in .env file."
            )

    @classmethod
    def print_config(cls):
        """Print current configuration (without sensitive data)."""
        print("Current Configuration:")
        print(f"  Team Hash: {cls.TEAM_HASH}")
        print(f"  Default Model: {cls.DEFAULT_MODEL_NAME}")
        print(f"  Track 1 Model: {cls.TRACK1_MODEL_NAME}")
        print(f"  Small Category: {cls.SMALL_CATEGORY}")
        print(f"  OpenRouter API Key: {'Set' if cls.OPENROUTER_API_KEY else 'Not Set'}")
        print(f"  OpenAI API Key: {'Set' if cls.OPENAI_API_KEY else 'Not Set'}")
        print(f"  Anthropic API Key: {'Set' if cls.ANTHROPIC_API_KEY else 'Not Set'}")


# Create a global config instance
config = Config()
