import os

from backend.config import GEMINI_MODEL, GEMINI_TIMEOUT_SECONDS


class MissingAPIKeyError(Exception):
    pass


def create_chat_model():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise MissingAPIKeyError("GOOGLE_API_KEY is not configured.")

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", GEMINI_MODEL),
        google_api_key=api_key,
        temperature=0.1,
        timeout=GEMINI_TIMEOUT_SECONDS,
        max_retries=1,
    )
