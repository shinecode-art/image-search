"""A stand-in model that sees only average colour, so these run in seconds without the real one."""

import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main
from app.main import create_app

COLOURS = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255)}


class ColourModel:
    def _unit(self, rows):
        a = np.array(rows, dtype=np.float32) + 1
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    def images(self, images):
        return self._unit([np.asarray(i.convert("RGB")).reshape(-1, 3).mean(axis=0) for i in images])

    def texts(self, texts):
        return self._unit([COLOURS[t] for t in texts])


def photo(colour, format="PNG", size=(40, 30), mode="RGB", **options):
    out = io.BytesIO()
    Image.new(mode, size, colour).save(out, format, **options)
    return out.getvalue()


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(ColourModel, tmp_path, tmp_path / "none"), base_url="http://127.0.0.1") as c:
        yield c


def add(client, data, name="photo"):
    response = client.post("/api/photos", content=data, params={"name": name})
    assert response.status_code == 200, response.text
    return response.json()


def names(response):
    assert response.status_code == 200, response.text
    return [p["name"] for p in response.json()["photos"]]


def fill(client):
    return {n: add(client, photo(c), n)["photo"]["id"] for n, c in {**COLOURS, "dark red": (90, 5, 5)}.items()}


def test_search_by_words_puts_the_best_first(client):
    fill(client)
    assert names(client.get("/api/search", params={"q": " red "}))[:2] == ["red", "dark red"]
    assert names(client.get("/api/search", params={"q": "blue"}))[0] == "blue"


def test_search_by_photo_does_not_add_it(client):
    fill(client)
    assert names(client.post("/api/search", content=photo((0, 200, 10))))[0] == "green"
    assert client.get("/api/photos").json()["total"] == 4


def test_similar_leaves_out_the_photo_itself(client):
    ids = fill(client)
    found = names(client.get(f"/api/photos/{ids['red']}/similar"))
    assert found[0] == "dark red" and "red" not in found and len(found) == 3


def test_good_matches_are_marked(client, monkeypatch):
    fill(client)
    monkeypatch.setattr(main, "GOOD_MATCH", 0.9)
    found = client.get("/api/search", params={"q": "red"}).json()["photos"]
    assert {p["name"] for p in found if p["good"]} == {"red", "dark red"}


def test_the_same_photo_is_kept_once(client):
    first, again = add(client, photo("red"), "a"), add(client, photo("red"), "b")
    assert first["new"] and not again["new"] and again["photo"] == first["photo"]
    assert client.get("/api/photos").json()["total"] == 1


def test_deleting_removes_everything(client, tmp_path):
    ids = fill(client)
    assert client.delete(f"/api/photos/{ids['red']}").status_code == 204
    assert "red" not in names(client.get("/api/search", params={"q": "red"}))
    assert client.get(f"/api/photos/{ids['red']}/full").status_code == 404
    assert client.get(f"/api/photos/{ids['red']}/similar").status_code == 404
    assert client.delete(f"/api/photos/{ids['red']}").status_code == 404
    assert len(list((tmp_path / "photos").iterdir())) == len(list((tmp_path / "thumbs").iterdir())) == 3


def test_ids_are_never_used_again(client):
    first = add(client, photo("red"))["photo"]["id"]
    client.delete(f"/api/photos/{first}")
    assert add(client, photo("blue"))["photo"]["id"] > first  # browsers keep pictures by id


def test_the_library_survives_a_restart(tmp_path):
    for _ in range(2):
        with TestClient(create_app(ColourModel, tmp_path, tmp_path / "none"), base_url="http://127.0.0.1") as c:
            fill(c)
            assert names(c.get("/api/search", params={"q": "green"}))[0] == "green"
            assert c.get("/api/photos").json()["total"] == 4


def test_a_failed_save_leaves_nothing_behind(client, tmp_path):
    (tmp_path / "photos").rmdir()
    with pytest.raises(FileNotFoundError):
        client.post("/api/photos", content=photo("red"))
    (tmp_path / "photos").mkdir()
    assert client.get("/api/photos").json()["total"] == 0
    assert add(client, photo("red"))["new"]


def test_pages_go_from_newest_to_oldest(client):
    fill(client)
    first = client.get("/api/photos", params={"limit": 3}).json()
    assert [p["name"] for p in first["photos"]] == ["dark red", "blue", "green"] and first["total"] == 4
    assert names(client.get("/api/photos", params={"limit": 3, "before": first["photos"][-1]["id"]})) == ["red"]


def test_phone_photos_are_turned_the_right_way_up(client):
    exif = Image.Exif()
    exif[0x0112] = 6  # stored on its side
    found = add(client, photo("red", "JPEG", (40, 30), exif=exif))["photo"]
    assert (found["width"], found["height"]) == (30, 40)
    thumb = Image.open(io.BytesIO(client.get(f"/api/photos/{found['id']}/thumb").content))
    assert thumb.size == (30, 40)


def test_transparent_pictures_are_put_on_white(client):
    key = add(client, photo((255, 0, 0, 0), mode="RGBA"))["photo"]["id"]
    thumb = Image.open(io.BytesIO(client.get(f"/api/photos/{key}/thumb").content))
    assert min(thumb.getpixel((5, 5))) > 250


def test_16_bit_grey_pictures_keep_their_shades(client):
    out = io.BytesIO()
    Image.fromarray(np.full((30, 40), 32768, dtype=np.uint16)).save(out, "PNG")
    key = add(client, out.getvalue())["photo"]["id"]
    thumb = Image.open(io.BytesIO(client.get(f"/api/photos/{key}/thumb").content))
    assert all(abs(c - 128) < 5 for c in thumb.getpixel((5, 5)))


@pytest.mark.parametrize("data", [b"", b"not a photo", photo("red", "GIF"), photo("red", size=(400, 400))[:200]])
def test_bad_files_are_explained(client, data):
    for path in ("/api/photos", "/api/search"):
        response = client.post(path, content=data)
        assert response.status_code == 422 and "JPEG, PNG or WebP" in response.json()["detail"]
    assert client.get("/api/photos").json()["total"] == 0


def test_size_limits(client, monkeypatch):
    monkeypatch.setattr("app.library.MAX_PIXELS", 1000)
    assert "megapixels" in client.post("/api/photos", content=photo("red")).json()["detail"]
    monkeypatch.setattr(main, "MAX_BYTES", 50)
    assert client.post("/api/photos", content=photo("red")).status_code == 413


def test_empty_library_and_empty_search(client):
    assert names(client.get("/api/search", params={"q": "red"})) == []
    assert client.get("/api/search", params={"q": "  "}).status_code == 422


def test_a_demo_can_be_searched_but_not_changed(tmp_path):
    credits = {"red": {"author": "A", "url": "https://example.com"}}
    (tmp_path / "credits.json").write_text(json.dumps(credits), "utf-8")
    with TestClient(create_app(ColourModel, tmp_path, tmp_path / "none"), base_url="http://127.0.0.1") as c:
        ids = fill(c)
        assert c.get("/api/info").json()["demo"] is False
    with TestClient(create_app(ColourModel, tmp_path, tmp_path / "none", demo=True), base_url="http://127.0.0.1") as c:
        assert c.get("/api/info").json() == {"demo": True, "credits": credits}
        assert c.post("/api/photos", content=photo("white")).status_code == 403
        assert c.delete(f"/api/photos/{ids['red']}").status_code == 403
        assert names(c.post("/api/search", content=photo("red")))[0] == "red"
        assert c.get("/api/photos").json()["total"] == 4


def test_other_sites_are_turned_away(client):
    assert client.post("/api/photos", content=photo("red"), headers={"Origin": "http://evil.example"}).status_code == 403
    assert client.get("/api/photos", headers={"Host": "evil.example"}).status_code == 400
    assert client.post("/api/photos", content=photo("red"), headers={"Origin": "http://127.0.0.1"}).status_code == 200
