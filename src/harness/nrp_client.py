"""NRP-hosted OpenAI-compatible LLM client, same pattern as
agent-failure-rft/instrumented_agent.py (NRP_API_BASE / NRP_API_KEY / NRP_MODEL
loaded from a .env file in the cwd). Used for fast zero/few-shot baseline
iteration before any GPU training job is needed.
"""
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def get_client() -> OpenAI:
    base_url = os.environ.get("NRP_API_BASE")
    api_key = os.environ.get("NRP_API_KEY")
    if not base_url or not api_key:
        raise RuntimeError(
            "NRP_API_BASE and NRP_API_KEY must both be set (e.g. via a .env "
            "file in the repo root, see .env.example) before calling the "
            "NRP-hosted endpoint."
        )
    return OpenAI(base_url=base_url, api_key=api_key)


def get_model() -> str:
    return os.environ.get("NRP_MODEL", "qwen3")


def complete(prompt: str, system: str, *, temperature: float = 0.0, max_tokens: int = 8192) -> str:
    """NRP's hosted qwen3 is a reasoning model: it spends completion tokens on
    a hidden `reasoning` field before `content`, so max_tokens must budget for
    both or `content` comes back None on truncation (finish_reason='length').
    Returns '' rather than None so callers (text_to_grid) treat it as a
    missed answer instead of crashing.
    """
    client = get_client()
    response = client.chat.completions.create(
        model=get_model(),
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content or ""
