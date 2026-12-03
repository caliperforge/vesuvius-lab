import asyncio
import base64
import functools
import hashlib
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
FILES = Path("results/files.json")
MAX_PAYLOAD = 24_000_000
OUT_OF_CREDIT = "credit balance is too low"
CACHE = ("cache_creation_input_tokens", "cache_read_input_tokens")


@functools.cache
def client():
    lines = (CONFIG / "env").read_text().splitlines()
    env = {k: v for k, _, v in (line.partition("=") for line in lines)}
    return anthropic.Anthropic(api_key=env["ANTHROPIC_API_KEY"])


def upload(content):
    ids = json.loads(FILES.read_text()) if FILES.exists() else {}

    def file(block):
        data = base64.b64decode(block["source"]["data"])
        sha = hashlib.sha256(data).hexdigest()
        if sha not in ids:
            ids[sha] = client().files.upload(file=(f"{sha}.png", data, block["source"]["media_type"]), expires_in_seconds=604800).id
            FILES.parent.mkdir(parents=True, exist_ok=True)
            FILES.write_text(json.dumps(ids))
        return block | {"source": {"type": "file", "file_id": ids[sha]}}

    return [file(b) if b["type"] == "image" and b["source"]["type"] == "base64" else b for b in content]


def ask(model, content, schema, *, backend, price, stage):
    images = [b["source"]["data"] for b in content if b["type"] == "image"]
    print(f"{len(images)} images, {sum(map(len, images))} bytes in base64", file=sys.stderr)
    if backend == "sdk" or backend == "auto" and FLAG.exists():
        return ask_sdk(model, content, schema)
    try:
        response = client().messages.create(
            model=model,
            max_tokens=4096,
            messages=[{"role": "user", "content": upload(content)}],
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
    size = len(json.dumps(content))
    if size > MAX_PAYLOAD:
        raise ValueError(f"a payload of {size} bytes in JSON passes the {MAX_PAYLOAD} byte cap")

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
