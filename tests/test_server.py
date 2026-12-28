import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from defects import server
from defects.data import load_split
from defects.runtime import Inspector


@pytest.fixture(scope="module")
def client(exported):
    return TestClient(server.create_app(Inspector(exported)))


def test_defective_photo_is_reported_with_a_heatmap(client, visa):
    sample = next(s for s in load_split(visa, "pcb1").test if s.defective)
    response = client.post("/inspect", content=sample.image.read_bytes())
    body = response.json()
    assert response.status_code == 200
    assert body["defective"] and body["score"] > body["threshold"]
    heat = Image.open(io.BytesIO(base64.b64decode(body["heatmapPng"])))
    assert heat.mode == "RGBA" and heat.size == (96, 96)
    assert heat.getchannel("A").getextrema()[1] > 0


def test_health_and_page(client):
    assert client.get("/health").json() == {"status": "ok", "category": "pcb1"}
    assert "Visual defect detection" in client.get("/").text


@pytest.mark.parametrize("body", [b"", b"not an image", b"\x89PNG\r\n\x1a\n" + b"\0" * 40, b"GIF89a" + b"\0" * 40])
def test_unreadable_bodies_are_client_errors(client, body):
    assert client.post("/inspect", content=body).status_code == 400


def test_oversized_uploads_are_refused(client, visa, monkeypatch):
    photo = load_split(visa, "pcb1").test[0].image.read_bytes()
    monkeypatch.setattr(server, "MAX_PIXELS", 100)
    assert client.post("/inspect", content=photo).status_code == 413
    monkeypatch.setattr(server, "MAX_BYTES", 100)
    assert client.post("/inspect", content=photo).status_code == 413


def test_photo_is_rotated_as_a_browser_shows_it(client):
    buffer = io.BytesIO()
    exif = Image.Exif()
    exif[274] = 6  # rotate 90 degrees to display
    Image.new("RGB", (120, 80), (100, 100, 100)).save(buffer, "JPEG", exif=exif)
    assert client.post("/inspect", content=buffer.getvalue()).json()["imageSize"] == [80, 120]
