"""
Configuration — environment loading and model setup.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── API & Model ──────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-nano")

# Model string in the provider:model format that create_deep_agent expects
MODEL = f"openai:{OPENAI_MODEL}"
