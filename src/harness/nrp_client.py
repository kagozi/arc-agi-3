"""NRP-hosted OpenAI-compatible LLM client, same pattern as
agent-failure-rft/instrumented_agent.py (NRP_API_BASE / NRP_API_KEY / NRP_MODEL
loaded from a .env file in the cwd). Used for fast zero/few-shot baseline
iteration before any GPU training job is needed.
"""
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


DEFAULT_TIMEOUT_S = 600.0


def get_client(*, timeout: float = DEFAULT_TIMEOUT_S) -> OpenAI:
    base_url = os.environ.get("NRP_API_BASE")
    api_key = os.environ.get("NRP_API_KEY")
    if not base_url or not api_key:
        raise RuntimeError(
            "NRP_API_BASE and NRP_API_KEY must both be set (e.g. via a .env "
            "file in the repo root, see .env.example) before calling the "
            "NRP-hosted endpoint."
        )
    # Without an explicit timeout, a huge prompt (e.g. a task with multiple
    # 30x30 train-pair grids) on NRP's hosted reasoning model can hang the
    # underlying request indefinitely -- confirmed empirically (a sweep run
    # sat blocked on one call for 25+ minutes with zero CPU progress before
    # being killed). Bound it so a slow/stuck call surfaces as a catchable
    # timeout instead of hanging the whole sweep.
    #
    # max_retries=0: also confirmed empirically -- the client's default
    # retry-on-timeout behavior means a single stuck call actually costs
    # up to (max_retries + 1) x timeout before raising (we saw 6+ minutes
    # against a 180s timeout). One honest failure, fast, beats three
    # retries of a call that was never going to succeed.
    return OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)


def get_model() -> str:
    return os.environ.get("NRP_MODEL", "qwen3")


def complete(prompt: str, system: str, *, temperature: float = 0.0, max_tokens: int = 16000) -> str:
    """NRP's hosted qwen3 is a reasoning model: it spends completion tokens on
    a hidden `reasoning` field before `content`, so max_tokens must budget for
    both or `content` comes back None on truncation (finish_reason='length').
    Returns '' rather than None so callers (text_to_grid) treat it as a
    missed answer instead of crashing.

    Confirmed empirically on ARC-AGI-2 eval tasks: even 8192 tokens and 272s
    of wall-clock time were sometimes not enough for this model to finish
    reasoning and emit any content at all (finish_reason='length', content
    empty) -- this is a real finding about reasoning-token exhaustion on
    hard tasks, not an infra bug. Bumped the default budget to 16000 and
    DEFAULT_TIMEOUT_S to 600s to give it a fair chance; some tasks may still
    exhaust the budget, which should be recorded as a result (reasoning
    never converged), not papered over.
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
