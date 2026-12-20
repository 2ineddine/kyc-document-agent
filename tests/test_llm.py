"""The model client: local-only guard and recovery from a crashed model server."""

from types import SimpleNamespace

import httpx
import pytest
from openai import InternalServerError
from pydantic import BaseModel

from kyc_assistant.reading import llm as llm_module
from kyc_assistant.reading.llm import LLMClient, LocalOnlyError, assert_local


class Answer(BaseModel):
    name: str | None = None


def response(content: str):
    message = SimpleNamespace(content=content)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def test_public_endpoints_are_refused():
    assert_local("http://localhost:11434/v1")
    assert_local("http://192.168.1.20:11434/v1")
    with pytest.raises(LocalOnlyError):
        assert_local("http://8.8.8.8/v1")


def test_a_crashed_server_is_waited_for(monkeypatch):
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: None)
    client = LLMClient("http://localhost:11434/v1", "test-model")
    crash = InternalServerError(
        "model runner has unexpectedly stopped",
        response=httpx.Response(500, request=httpx.Request("POST", "http://localhost:11434")),
        body=None,
    )
    calls = iter([crash, response('{"name": "DUPONT"}')])

    def create(**kwargs):
        item = next(calls)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(client.client.chat.completions, "create", create)
    obj, meta = client.structured("system", "user", Answer, "answer")
    assert obj.name == "DUPONT"
    assert meta.server_restarts == 1 and meta.attempts == 1
