"""Manages connections and structured/text requests to the Google Gemini API."""

import json
from google import genai
from google.genai import errors, types

from config import get_gemini_api_key, get_gemini_model


class GeminiClientError(Exception):
    """Raised when Gemini cannot be reached or returns an invalid response."""


def is_gemini_configured() -> bool:
    """Return True when a non-placeholder Gemini API key is configured."""
    return bool(get_gemini_api_key())


def create_gemini_client() -> genai.Client:
    """Create an authenticated Google Gen AI SDK client."""
    api_key = get_gemini_api_key()
    if not api_key:
        raise GeminiClientError(
            "Gemini API key is not configured. Set GEMINI_API_KEY (or GOOGLE_API_KEY) "
            "in your .env file or environment variables."
        )
    try:
        return genai.Client(api_key=api_key)
    except Exception as exc:
        raise GeminiClientError(_format_api_error(exc)) from exc


def _format_api_error(exc: Exception, model_name: str | None = None) -> str:
    """Translate SDK/network exceptions into clear messages without leaking secrets."""
    active_model = model_name or get_gemini_model()
    if isinstance(exc, errors.APIError):
        status = getattr(exc, "code", None)
        err_msg = str(getattr(exc, "message", "") or exc).lower()
        if status in (401, 403) or "api key" in err_msg or "unauthenticated" in err_msg:
            return "Gemini authentication failed. Please verify your API key is valid and active."
        if status == 404 or (status == 400 and "model" in err_msg) or "not found" in err_msg:
            return (
                f"Invalid or unavailable Gemini model '{active_model}'. "
                "Check GEMINI_MODEL in your .env file or environment settings."
            )
        if status == 400:
            return (
                f"Gemini API rejected the request for model '{active_model}' (HTTP 400)."
            )
        if status == 429:
            return "Gemini API rate limit or quota exceeded. Please wait a moment and try again."
        return f"Gemini API returned an error (status {status or 'unknown'})."

    if isinstance(exc, (TimeoutError, ConnectionError, OSError)) or any(
        base.__name__ in {"TransportError", "NetworkError", "TimeoutException", "ConnectError"}
        for base in type(exc).__mro__
    ):
        return "Network error while contacting Gemini API. Check your internet connection."

    return "Unexpected error while communicating with Gemini API."


def generate_structured_json(
    prompt: str,
    response_schema,
    system_instruction: str = "",
    client=None,
    model: str | None = None,
) -> dict:
    """Call Gemini and parse a structured JSON object matching response_schema."""
    active_client = client or create_gemini_client()
    active_model = model or get_gemini_model()

    config = types.GenerateContentConfig(
        system_instruction=system_instruction or None,
        temperature=0.1,
        response_mime_type="application/json",
        response_schema=response_schema,
    )

    try:
        response = active_client.models.generate_content(
            model=active_model,
            contents=prompt,
            config=config,
        )
    except GeminiClientError:
        raise
    except Exception as exc:
        raise GeminiClientError(_format_api_error(exc, model_name=active_model)) from exc

    raw_text = getattr(response, "text", None)
    if not raw_text:
        raise GeminiClientError("Gemini returned an empty response.")

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise GeminiClientError("Gemini returned malformed JSON that could not be parsed.") from exc

    if not isinstance(parsed, dict):
        raise GeminiClientError("Gemini JSON response must be an object.")

    return parsed


def generate_text_response(
    prompt: str,
    system_instruction: str = "",
    client=None,
    model: str | None = None,
) -> str:
    """Call Gemini to generate a plain-language business explanation."""
    active_client = client or create_gemini_client()
    active_model = model or get_gemini_model()

    config = types.GenerateContentConfig(
        system_instruction=system_instruction or None,
        temperature=0.25,
    )

    try:
        response = active_client.models.generate_content(
            model=active_model,
            contents=prompt,
            config=config,
        )
    except GeminiClientError:
        raise
    except Exception as exc:
        raise GeminiClientError(_format_api_error(exc, model_name=active_model)) from exc

    raw_text = (getattr(response, "text", None) or "").strip()
    if not raw_text:
        raise GeminiClientError("Gemini returned an empty explanation.")
    return raw_text
