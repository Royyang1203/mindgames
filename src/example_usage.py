"""
Example usage of the configuration system.
This script demonstrates how to use the centralized configuration management.
"""

from config import config


def main():
    """Demonstrate configuration usage."""

    # Print current configuration
    print("=== Configuration Demo ===")
    config.print_config()
    print()

    # Validate configuration
    try:
        config.validate_required_keys()
        print("✅ Configuration validation passed!")
    except ValueError as e:
        print(f"❌ Configuration error: {e}")
        print("\nTo fix this:")
        print("1. Copy env.example to .env")
        print("2. Fill in your actual values in .env")
        print("3. Get your OpenRouter API key from https://openrouter.ai/")
        return

    # Example usage in different scenarios
    print("\n=== Example Usage ===")

    # Offline play scenario
    print("For offline play:")
    print(f"  Model: {config.DEFAULT_MODEL_NAME}")
    print(f"  API Key: {'Available' if config.OPENROUTER_API_KEY else 'Missing'}")

    # Online competition scenario
    print("\nFor online competition:")
    print(f"  Team Hash: {config.TEAM_HASH}")
    print(f"  Track 1 Model: {config.TRACK1_MODEL_NAME}")
    print(f"  Small Category: {config.SMALL_CATEGORY}")

    # Optional features
    if config.OPENAI_API_KEY:
        print("  OpenAI API: Available")
    if config.ANTHROPIC_API_KEY:
        print("  Anthropic API: Available")


if __name__ == "__main__":
    main()
