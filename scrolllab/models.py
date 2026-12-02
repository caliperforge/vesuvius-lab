import asyncio
import functools
import json
import sys
from datetime import date
from pathlib import Path
from typing import cast

import anthropic
from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

CONFIG = Path.home() / ".config/caliperforge"
FLAG = CONFIG / "api_credit_out"
LEDGER = Path("results/api_spend.jsonl")
OUT_OF_CREDIT = "credit balance is too low"
CACHE = ("cache_creation_input_tokens", "cache_read_input_tokens")


@functools.cache
def client():
    lines = (CONFIG / "env").read_text().splitlines()
    env = {k: v for k, _, v in (line.partition("=") for line in lines)}
    return anthropic.Anthropic(api_key=env["ANTHROPIC_API_KEY"])


def ask(model, content, schema, *, backend, price, stage):
    if backend == "sdk" or backend == "auto" and FLAG.exists():
        return ask_sdk(model, content, schema)
    try:
        response = client().messages.create(
            model=model,
            max_tokens=4096,
            messages=[{"role": "user", "content": content}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
    except Exception as error:
        if backend == "api" or OUT_OF_CREDIT not in str(error):
            raise
        FLAG.touch()
        print(error, file=sys.stderr)
        return ask_sdk(model, content, schema)
    tokens = [response.usage.input_tokens, response.usage.output_tokens]
    write, read = (getattr(response.usage, k) or 0 for k in CACHE)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as ledger:
        cost = (tokens[0] * price[0] + tokens[1] * price[1] + (write * 1.25 + read * 0.1) * price[0]) / 1e6
        ledger.write(json.dumps({"date": date.today().isoformat(), "model": model, "tokens": tokens, "cost": cost, "stage": stage}) + "\n")
    blocks = [b for b in response.content if b.type == "text"]
    try:
        answer = json.loads(blocks[0].text)
    except (IndexError, ValueError):
        answer = None
    return answer, {"backend": "api", "input_tokens": tokens[0], "output_tokens": tokens[1], **dict(zip(CACHE, (write, read)))}


def ask_sdk(model, content, schema):
    async def prompt():
        yield {"type": "user", "message": {"role": "user", "content": content}, "parent_tool_use_id": None, "session_id": "default"}

    async def results():
        options = ClaudeAgentOptions(model=model, output_format={"type": "json_schema", "schema": schema}, tools=[], setting_sources=[])
        return [m async for m in query(prompt=prompt(), options=options) if isinstance(m, ResultMessage)]

    result = asyncio.run(results())[-1]
    if result.is_error:
        raise RuntimeError(f"Agent SDK run ended {result.subtype}: {result.errors}")
    usage = cast(dict, result.usage)
    return result.structured_output, {
        "backend": "sdk", "input_tokens": usage["input_tokens"], "output_tokens": usage["output_tokens"], **{k: usage.get(k, 0) for k in CACHE}
    }
