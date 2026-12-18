import os
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


# Models offered to callers that let a user choose (the web UI, batch drivers).
# Open-weight only: a public deployment should not depend on anyone's paid API
# key, and a report should be reproducible from the recorded model name alone.
# OpenAI deployments expose only the administrator-configured OPENAI_MODEL.
AVAILABLE_MODELS: dict[str, dict] = {
    "gemma4:e4b": {
        "label": "Gemma 4 E4B",
        "notes": "Local Ollama model.",
        "size_gb": 6.6,
    },
    "granite4.2:8b": {
        "label": "Granite 4.2 8B",
        "notes": "Local Ollama model.",
        "size_gb": 5.3,
    },
    "qwen3.5:9b": {
        "label": "Qwen3.5 9B",
        "notes": "Fastest. Good for iterating; weakest at full-text extraction.",
        "size_gb": 6.6,
    },
    "qwen3.5:27b": {
        "label": "Qwen3.5 27B",
        "notes": "Balanced speed and extraction quality. Default.",
        "size_gb": 17.4,
    },
    "qwen3.8:27b": {
        "label": "Qwen3.8 27B",
        "notes": "Local Ollama model.",
        "size_gb": 17.0,
    },
    "muse-glimmer:latest": {
        "label": "Muse Glimmer",
        "notes": "Local Ollama model.",
        "size_gb": 18.0,
    },
    "gpt-oss:120b": {
        "label": "GPT-OSS 120B",
        "notes": "Most capable and slowest; needs the most VRAM.",
        "size_gb": 65.4,
    },
}

DEFAULT_MODEL = "qwen3.5:27b"


def get_model_config() -> dict:
    """Return the provider-specific catalog without contacting an LLM service."""
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if provider == "openai":
        model = os.getenv("OPENAI_MODEL", "").strip()
        if not model:
            raise ValueError("Set OPENAI_MODEL when LLM_PROVIDER=openai")
        return {
            "provider": provider,
            "default": model,
            "models": {model: {"label": model, "notes": "Configured OpenAI model; API usage may incur charges."}},
        }
    if provider != "ollama":
        raise ValueError(f"Unsupported LLM_PROVIDER {provider!r}; use ollama or openai")
    configured = os.getenv("OLLAMA_MODELS")
    names = list(AVAILABLE_MODELS) if configured is None else list(dict.fromkeys(
        name.strip() for name in configured.split(",") if name.strip()
    ))
    if not names:
        raise ValueError("OLLAMA_MODELS must contain at least one supported model tag")
    unknown = set(names) - AVAILABLE_MODELS.keys()
    if unknown:
        raise ValueError(f"Unsupported OLLAMA_MODELS: {', '.join(sorted(unknown))}")
    default = os.getenv("OLLAMA_MODEL", "").strip() or (DEFAULT_MODEL if DEFAULT_MODEL in names else names[0])
    if default not in names:
        raise ValueError(f"OLLAMA_MODEL {default!r} is not in the configured OLLAMA_MODELS")
    return {"provider": provider, "default": default,
            "models": {name: AVAILABLE_MODELS[name] for name in names}}


def resolve_model(name: str | None) -> str:
    """Validate a selection against the configured provider's catalog."""
    config = get_model_config()
    model = name or config["default"]
    if model not in config["models"]:
        raise ValueError(
            f"Unknown model {model!r} for {config['provider']}. "
            f"Available: {', '.join(config['models'])}"
        )
    return model


def get_llm(model: str | None = None) -> BaseChatModel:
    """Build a client for the configured provider and validated model."""
    config = get_model_config()
    model_name = resolve_model(model)
    if config["provider"] == "openai":
        return ChatOpenAI(
            model=model_name,
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY"),
        )
    return ChatOllama(
        model=model_name,
        temperature=0,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "32768")),
        reasoning=os.getenv("OLLAMA_REASONING", "false").lower() == "true",
    )


def get_embedder():
    """
    Returns an embedding model.

    Provider follows LLM_PROVIDER env var.
    - Ollama: defaults to nomic-embed-text (override with OLLAMA_EMBED_MODEL)
    - OpenAI: defaults to text-embedding-3-small (override with OPENAI_EMBED_MODEL)

    nomic-embed-text is ~274 MB, runs on CPU if needed, and handles 8 K tokens —
    more than enough for 600-char full-text chunks.
    """
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    if provider == "openai":
        return OpenAIEmbeddings(
            model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
            api_key=os.getenv("OPENAI_API_KEY"),
        )
    else:
        return OllamaEmbeddings(
            model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            base_url=base_url,
        )
