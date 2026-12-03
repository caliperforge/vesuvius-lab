import base64
import hashlib
import json
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import pytest
from claude_agent_sdk import ResultMessage

from scrolllab import models

CONTENT = [{"type": "text", "text": "Score the square."}]
SCHEMA = {"type": "object", "properties": {"grid": {"type": "array"}}}
ANSWER = {"grid": [[0.25, 0.5], [0.75, 1.0]]}
STAGE = "data/h2h/claude-opus-5-5"
OUT_OF_CREDIT = f"Error code: 400 - Your {models.OUT_OF_CREDIT} to access the Anthropic API."
RESULT = ResultMessage(
    subtype="success",
    duration_ms=1,
    duration_api_ms=1,
    is_error=False,
    num_turns=1,
    session_id="default",
    usage={"input_tokens": 900, "output_tokens": 100},
    structured_output=ANSWER,
)


def image(data):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(data).decode()}}


def file(file_id):
    return {"type": "image", "source": {"type": "file", "file_id": file_id}}


EXAMPLES = {"type": "text", "text": "Examples.", "cache_control": {"type": "ephemeral"}}
TILES = [[image(b"sheet"), EXAMPLES, image(tile), *CONTENT] for tile in (b"tile 1", b"tile 2")]


def response(text, write=None, read=None):
    usage = SimpleNamespace(input_tokens=1000, output_tokens=200, cache_creation_input_tokens=write, cache_read_input_tokens=read)
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], usage=usage)


class Api:
    def __init__(self, *outcomes):
        self.outcomes, self.calls, self.messages, self.files, self.uploads = list(outcomes), [], self, self, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def upload(self, **kwargs):
        self.uploads.append(kwargs)
        return SimpleNamespace(id=f"file_{len(self.uploads)}")


class Sdk:
    def __init__(self, *messages):
        self.messages, self.calls = messages, []

    async def __call__(self, *, prompt, options):
        self.calls.append(([m async for m in prompt], options))
        for message in self.messages:
            yield message


@pytest.fixture
def stage(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(models, "FLAG", tmp_path / "api_credit_out")


def ask(backend, content=CONTENT):
    return models.ask("claude-opus-5-5", content, SCHEMA, backend=backend, price=[5.0, 25.0], stage=STAGE)


def test_auto_switches_to_sdk_when_credit_runs_out(stage, monkeypatch, capsys):
    api, sdk = Api(RuntimeError(OUT_OF_CREDIT)), Sdk(SimpleNamespace(), RESULT)
    monkeypatch.setattr(models, "client", lambda: api)
    monkeypatch.setattr(models, "query", sdk)
    used = {"backend": "sdk", "input_tokens": 900, "output_tokens": 100, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    assert ask("auto") == ask("auto") == (ANSWER, used)
    assert models.FLAG.exists()
    assert capsys.readouterr().err == f"0 images, 0 bytes in base64\n{OUT_OF_CREDIT}\n0 images, 0 bytes in base64\n"
    assert len(api.calls) == 1
    user = {"type": "user", "message": {"role": "user", "content": CONTENT}, "parent_tool_use_id": None, "session_id": "default"}
    for prompt, options in sdk.calls:
        assert prompt == [user]
        assert (options.model, options.output_format) == ("claude-opus-5-5", {"type": "json_schema", "schema": SCHEMA})
        assert options.tools == options.setting_sources == []
    assert len(sdk.calls) == 2


def test_auto_starts_on_sdk_with_flag(stage, monkeypatch):
    models.FLAG.touch()
    monkeypatch.setattr(models, "client", lambda: pytest.fail("auto made a client with the flag set"))
    monkeypatch.setattr(models, "query", Sdk(RESULT))
    assert ask("auto")[1]["backend"] == "sdk"


def test_sdk_answers_as_api_does_and_spends_nothing(stage, monkeypatch):
    monkeypatch.setattr(models, "query", Sdk(RESULT))
    monkeypatch.setattr(models, "client", lambda: Api(response(json.dumps(ANSWER))))
    assert ask("sdk")[0] == ask("api")[0] == ANSWER
    assert len(models.LEDGER.read_text().splitlines()) == 1
    monkeypatch.setattr(models, "query", Sdk(replace(RESULT, subtype="error_max_structured_output_retries", is_error=True, errors=["no grid"])))
    with pytest.raises(RuntimeError, match=r"error_max_structured_output_retries: \['no grid'\]$"):
        ask("sdk")


def test_ledger_gains_a_line_per_api_call(stage, monkeypatch):
    api = Api(response("not json"), response(json.dumps(ANSWER), write=400, read=2000))
    monkeypatch.setattr(models, "client", lambda: api)
    used = {"backend": "api", "input_tokens": 1000, "output_tokens": 200, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    assert ask("api") == (None, used)
    assert ask("api") == (ANSWER, used | {"cache_creation_input_tokens": 400, "cache_read_input_tokens": 2000})
    line = {"date": date.today().isoformat(), "model": "claude-opus-5-5", "tokens": [1000, 200], "cost": 0.01, "stage": STAGE}
    assert [json.loads(s) for s in models.LEDGER.read_text().splitlines()] == [line, line | {"cost": 0.0135}]


@pytest.mark.parametrize("backend", ["api", "auto"])
def test_api_uploads_each_distinct_image_once_and_sends_files(backend, stage, monkeypatch, capsys):
    api = Api(response(json.dumps(ANSWER)), response(json.dumps(ANSWER)))
    monkeypatch.setattr(models, "client", lambda: api)
    for tile in TILES:
        ask(backend, tile)
    files = [(f"{hashlib.sha256(data).hexdigest()}.png", data, "image/png") for data in (b"sheet", b"tile 1", b"tile 2")]
    assert api.uploads == [{"file": f, "expires_in_seconds": 604800} for f in files]
    sent = [call["messages"][0]["content"] for call in api.calls]
    assert sent == [[file("file_1"), EXAMPLES, file(f"file_{n}"), *CONTENT] for n in (2, 3)]
    assert capsys.readouterr().err.splitlines() == ["2 images, 16 bytes in base64"] * 2


def test_files_json_spares_a_fresh_client_any_upload(stage, monkeypatch):
    first, fresh = Api(response(json.dumps(ANSWER))), Api(response(json.dumps(ANSWER)))
    monkeypatch.setattr(models, "client", lambda: first)
    ask("api", TILES[0])
    monkeypatch.setattr(models, "client", lambda: fresh)
    ask("api", TILES[0])
    assert models.FILES.exists()
    assert fresh.uploads == []
    assert fresh.calls[0]["messages"] == first.calls[0]["messages"]


def test_sdk_refuses_a_payload_over_the_cap(stage, monkeypatch):
    sdk = Sdk(RESULT)
    monkeypatch.setattr(models, "query", sdk)
    with pytest.raises(ValueError, match=r"^a payload of 25000088 bytes in JSON passes the 24000000 byte cap$"):
        ask("sdk", [image(bytes(18_750_000))])
    assert sdk.calls == []


@pytest.mark.parametrize("backend, error", [("api", OUT_OF_CREDIT), ("auto", "Error code: 529 - Overloaded")])
def test_other_api_errors_propagate_without_flag(backend, error, stage, monkeypatch):
    monkeypatch.setattr(models, "client", lambda: Api(RuntimeError(error)))
    monkeypatch.setattr(models, "query", Sdk())
    with pytest.raises(RuntimeError) as raised:
        ask(backend)
    assert str(raised.value) == error
    assert not models.FLAG.exists()
