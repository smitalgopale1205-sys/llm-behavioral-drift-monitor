"""
llm.py
------
Responsible ONLY for talking to the Groq API:
- Creating the Groq client
- Sending a prompt and getting a response back
- Measuring how long the response took
- Turning Groq errors into simple, friendly messages

No Streamlit code and no analysis code lives here on purpose, so this
file can be explained on its own in a viva: "this is the only file that
knows about Groq."
"""

import os
import time
from groq import Groq

try:
    # These specific exception classes come from the Groq SDK.
    # We import them so we can show a friendly, specific message for each
    # error type instead of one generic "something went wrong" message.
    from groq import (
        AuthenticationError,
        RateLimitError,
        APIConnectionError,
        APIStatusError,
    )
except ImportError:
    # Fallback in case the installed groq version doesn't expose these
    # under the same names - the general Exception handler below will
    # still catch problems.
    AuthenticationError = RateLimitError = APIConnectionError = APIStatusError = Exception


# ---------------------------------------------------------------------------
# List of Groq models offered in the Streamlit dropdown.
# IMPORTANT: Groq periodically retires/renames models. If a model below
# stops working, just update this list - nothing else in the project
# needs to change.
# ---------------------------------------------------------------------------
AVAILABLE_MODELS = [
    "openai/gpt-oss-20b",
]


class LLMError(Exception):
    """A simple custom exception carrying a user-friendly message."""
    pass


def get_groq_client() -> Groq:
    """
    Build and return a Groq client using the GROQ_API_KEY environment
    variable. Raises LLMError with a clear message if the key is missing.
    The key itself is never printed or shown anywhere.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or not api_key.strip():
        raise LLMError(
            "GROQ_API_KEY is missing. Create a .env file in the project "
            "folder (see .env.example) and set GROQ_API_KEY=your_key_here."
        )
    return Groq(api_key=api_key)


def query_model(client: Groq, prompt: str, model: str, temperature: float) -> tuple:
    """
    Send 'prompt' to the given Groq 'model' at the given 'temperature'.

    Returns a tuple: (response_text, response_time_seconds)

    Raises LLMError with a friendly message if anything goes wrong.
    """
    start_time = time.time()

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
    except AuthenticationError:
        raise LLMError(
            "Groq rejected the API key (authentication failed). "
            "Please check that GROQ_API_KEY in your .env file is correct."
        )
    except RateLimitError:
        raise LLMError(
            "Groq rate limit / quota reached. Please wait a moment before "
            "trying again. (The app does not auto-retry, to avoid making "
            "the quota problem worse.)"
        )
    except APIConnectionError:
        raise LLMError(
            "Could not connect to Groq. Please check your internet "
            "connection and try again."
        )
    except APIStatusError as e:
        raise LLMError(f"Groq API returned an error (status code: {e.status_code}).")
    except Exception as e:
        raise LLMError(f"Unexpected error while calling Groq: {e}")

    response_time = time.time() - start_time

    # Defensive check: make sure Groq actually returned some text.
    if not completion.choices or not completion.choices[0].message.content:
        raise LLMError("Groq returned an empty response. Please try again.")

    response_text = completion.choices[0].message.content.strip()

    if response_text == "":
        raise LLMError("Groq returned an empty response. Please try again.")

    return response_text, response_time
