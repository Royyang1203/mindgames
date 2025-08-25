# Environment Variables Setup

This document explains how to set up environment variables for the MindGames project.

## Quick Setup

1. **Copy the example file:**
   ```bash
   cp env.example .env
   ```

2. **Edit the .env file** with your actual values:
   ```bash
   # Edit .env file with your actual API keys and team information
   nano .env
   ```

3. **Install dependencies:**
   ```bash
   uv sync
   ```

## Required Environment Variables

### API Keys
- `OPENROUTER_API_KEY`: Your OpenRouter API key for accessing LLM models
  - Get one from: https://openrouter.ai/
  - Required for offline play and agent interactions

### Team Configuration
- `TEAM_HASH`: Your unique team verification code from registration
  - Format: `MG25-XXXXXXXXXX`
  - Required for online competition participation

### Model Configuration
- `DEFAULT_MODEL_NAME`: Default model for offline play
  - Default: `google/gemini-2.0-flash-lite-001`
- `TRACK1_MODEL_NAME`: Model for Track 1 (Social Detection)
  - Default: `Qwen/Qwen3-4B`

### Competition Settings
- `SMALL_CATEGORY`: Set to `True` to participate in efficient division
  - Default: `False`

## Optional Environment Variables

- `OPENAI_API_KEY`: OpenAI API key (if using OpenAI models)
- `ANTHROPIC_API_KEY`: Anthropic API key (if using Claude models)

## Usage in Code

```python
from config import config

# Access configuration values
api_key = config.OPENROUTER_API_KEY
team_hash = config.TEAM_HASH
model_name = config.DEFAULT_MODEL_NAME

# Validate configuration
config.validate_required_keys()

# Print current configuration
config.print_config()
```

## Example .env File

```env
# API Keys
OPENROUTER_API_KEY=your_actual_openrouter_api_key_here

# Team Configuration
TEAM_HASH=MG25-ABC123XYZ

# Model Configuration
DEFAULT_MODEL_NAME=google/gemini-2.0-flash-lite-001
TRACK1_MODEL_NAME=Qwen/Qwen3-4B

# Competition Settings
SMALL_CATEGORY=False

# Optional API Keys
# OPENAI_API_KEY=your_openai_api_key_here
# ANTHROPIC_API_KEY=your_anthropic_api_key_here
```

## Security Notes

- Never commit your `.env` file to version control
- The `.env` file is already in `.gitignore`
- Keep your API keys secure and don't share them
- Use different API keys for development and production

## Testing Configuration

Run the example script to test your configuration:

```bash
python src/example_usage.py
```

This will validate your configuration and show you what's set up correctly.
