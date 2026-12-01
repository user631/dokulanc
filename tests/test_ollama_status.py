import pytest
import requests

from dokulanc.extractor import LlmError, OllamaClient
from dokulanc.pipeline import Pipeline


class Response:
    def __init__(self, value):
        self.value = value

    def raise_for_status(self):
        pass

    def json(self):
        return self.value


def test_model_list_and_running_status(monkeypatch):
    def get(url, timeout):
        if url.endswith("/tags"):
            return Response({"models": [{"name": "b:latest"}, {"name": "a:latest"}]})
        return Response({"models": [{"name": "a:latest", "size": 200, "size_vram": 100, "context_length": 8192}]})

    monkeypatch.setattr(requests, "get", get)
    client = OllamaClient("a:latest")
    assert client.list_models() == ["a:latest", "b:latest"]
    assert client.available() == (True, "ok")
    assert client.running_models()[0]["size_vram"] == 100


def test_model_list_failure_is_explicit(monkeypatch):
    def get(url, timeout):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests, "get", get)
    client = OllamaClient()
    with pytest.raises(LlmError, match="offline"):
        client.list_models()
    assert client.available()[0] is False


def test_invalid_model_response_is_explicit(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda url, timeout: Response({"models": [{}]}))
    with pytest.raises(LlmError, match="modellnevet"):
        OllamaClient().list_models()


@pytest.mark.parametrize("disabled", [False, True])
def test_pipeline_controls_thinking_in_ollama_requests(monkeypatch, disabled):
    payloads = []

    def post(url, json, timeout):
        payloads.append(json)
        return Response({"message": {"content": '{"ok": true}'}})

    monkeypatch.setattr(requests, "post", post)
    client = Pipeline(disable_thinking=disabled).extractor.client
    assert client.chat_json([], {}) == {"ok": True}
    if disabled:
        assert payloads[0]["think"] is False
    else:
        assert "think" not in payloads[0]
