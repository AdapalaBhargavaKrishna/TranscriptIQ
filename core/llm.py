import os

from dotenv import load_dotenv

load_dotenv()

# DEFAULT_PROVIDER = "mistralai"
# DEFAULT_MODEL = "mistral-small-latest"

DEFAULT_PROVIDER = "groq"
DEFAULT_MODEL = "openai/gpt-oss-120b"
PROVIDER_KEY_ENV = {
    "mistralai": "MISTRAL_API_KEY",
    "groq": "GROQ_API_KEY",
}


def get_llm_settings() -> dict[str, str | bool]:
    provider = os.getenv("LLM_PROVIDER", DEFAULT_PROVIDER).strip()
    model = os.getenv("LLM_MODEL", DEFAULT_MODEL).strip()
    key_env = os.getenv("LLM_API_KEY_ENV", PROVIDER_KEY_ENV.get(provider, "LLM_API_KEY"))
    api_key = os.getenv("LLM_API_KEY") or os.getenv(key_env)

    return {
        "provider": provider,
        "model": model,
        "key_env": key_env,
        "has_api_key": bool(api_key),
    }


def get_llm():
    settings = get_llm_settings()
    if not settings["has_api_key"]:
        raise RuntimeError(
            f"{settings['key_env']} is not set in the environment / .env"
        )

    api_key = os.getenv("LLM_API_KEY") or os.getenv(str(settings["key_env"]))
    from langchain.chat_models import init_chat_model

    return init_chat_model(
        model=str(settings["model"]),
        model_provider=str(settings["provider"]),
        api_key=api_key,
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.3")),
    )
