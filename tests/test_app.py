from pathlib import Path
from threading import Event
from time import sleep

import cv2
import numpy as np
import requests
from streamlit.testing.v1 import AppTest

from dokulanc import config
from dokulanc.document import Document
from dokulanc.pipeline import Pipeline


class Response:
    def __init__(self, value):
        self.value = value

    def raise_for_status(self):
        pass

    def json(self):
        return self.value


def test_process_button_model_dropdown_and_memory_status(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SAMPLES_DIR", tmp_path)
    cv2.imwrite(str(tmp_path / "sample.png"), np.full((20, 20, 3), 255, np.uint8))
    monkeypatch.setattr(
        requests, "get",
        lambda url, timeout: Response({"models": (
            [{"name": "one:latest"}, {"name": "two:latest"}] if url.endswith("/tags") else
            [{"name": "one:latest", "size": 200, "size_vram": 100, "context_length": 8192}]
        )}),
    )
    calls = []

    def process(self, img, source):
        calls.append((source, self.ocr_name, self.rapidocr_backend, self.llm_model, self.disable_thinking))
        return Document(source=source, image=img, original_image=img, timings={"elofeldolgozas": 0.1})

    monkeypatch.setattr(Pipeline, "process_image", process)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"), default_timeout=20).run()
    assert not app.exception
    assert app.selectbox[1].options == ["one:latest", "two:latest"]
    assert any("rendszermemóriát" in warning.value for warning in app.warning)
    assert any("8 192 token" in text.value for text in app.markdown)

    app.multiselect[0].select("sample.png").run()
    assert not calls
    app.selectbox[1].select("two:latest").run()
    assert not calls
    app.selectbox[1].select("one:latest").run()
    app.selectbox[0].select("rapidocr").run()
    app.selectbox[1].select("openvino").run()
    app.checkbox[0].check().run()
    assert not calls
    next(button for button in app.button if button.label == "Feldolgozás indítása").click().run()
    assert not app.exception
    assert calls == [("sample.png", "rapidocr", "openvino", "one:latest", True)]
    app.slider[0].set_value(0.65).run()
    assert len(calls) == 1
    app.checkbox[0].uncheck().run()
    next(button for button in app.button if button.label == "Feldolgozás indítása").click().run()
    assert calls[-1] == ("sample.png", "rapidocr", "openvino", "one:latest", False)


def test_no_models_still_allows_processing_without_llm(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SAMPLES_DIR", tmp_path)
    cv2.imwrite(str(tmp_path / "sample.png"), np.full((20, 20, 3), 255, np.uint8))
    monkeypatch.setattr(requests, "get", lambda url, timeout: Response({"models": []}))
    calls = []

    def process(self, img, source):
        calls.append(self.use_llm)
        return Document(source=source, image=img, original_image=img, timings={"elofeldolgozas": 0.1})

    monkeypatch.setattr(Pipeline, "process_image", process)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"), default_timeout=20).run()
    assert not app.exception
    app.multiselect[0].select("sample.png").run()
    next(button for button in app.button if button.label == "Feldolgozás indítása").click().run()
    assert not app.exception
    assert calls == [False]


def test_resource_status_updates_during_processing(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SAMPLES_DIR", tmp_path)
    cv2.imwrite(str(tmp_path / "sample.png"), np.full((20, 20, 3), 255, np.uint8))
    running = Event()
    polls = []

    def get(url, timeout):
        if url.endswith("/tags"):
            return Response({"models": [{"name": "one:latest"}]})
        polls.append(running.is_set())
        models = [{"name": "one:latest", "size": 200, "size_vram": 100, "context_length": 8192}] if running.is_set() else []
        return Response({"models": models})

    def process(self, img, source):
        running.set()
        sleep(2.2)
        return Document(source=source, image=img, original_image=img, timings={"elofeldolgozas": 0.1})

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(Pipeline, "process_image", process)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"), default_timeout=20).run()
    app.multiselect[0].select("sample.png").run()
    next(button for button in app.button if button.label == "Feldolgozás indítása").click().run()
    assert not app.exception
    assert polls.count(True) >= 2
    assert any("rendszermemóriát" in warning.value for warning in app.warning)
