"""Central configuration settings for InsightFlow AI."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Base paths
BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"
DB_PATH = DATA_DIR / "insightflow.db"

# Load variables from the project .env file if it exists
load_dotenv(dotenv_path=ENV_PATH)

# App metadata
APP_NAME = "InsightFlow AI"
APP_TAGLINE = "AI-Powered Business Intelligence Platform"

# Upload limits and supported formats
ALLOWED_EXTENSIONS = ["csv", "xlsx", "xls"]
MAX_FILE_SIZE_MB = 20

# Default Gemini model
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "your_api_key_here"}


def get_gemini_api_key() -> str:
    """Read Gemini API key safely from environment variables or Streamlit secrets."""
    env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    env_key = env_key.strip()
    if env_key and env_key not in PLACEHOLDER_KEYS:
        return env_key

    # Fall back to Streamlit secrets only if available and configured
    try:
        import streamlit as st

        secret_key = st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY") or ""
        secret_key = str(secret_key).strip()
        if secret_key and secret_key not in PLACEHOLDER_KEYS:
            return secret_key
    except Exception:
        pass

    return ""


def get_gemini_model() -> str:
    """Return the configured Gemini model identifier."""
    model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    return model or DEFAULT_GEMINI_MODEL


GEMINI_API_KEY = get_gemini_api_key()
GEMINI_MODEL = get_gemini_model()
