"""The photo library: files on disk, details and vectors in SQLite, search in memory."""

import hashlib
import io
import sqlite3
import threading
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

FORMATS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}
MAX_PIXELS = 60_000_000
THUMB = 480


class BadPhoto(Exception):
    """The message is shown to the user."""


def open_photo(data: bytes) -> tuple[Image.Image, str]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)  # checked just below
            image = Image.open(io.BytesIO(data), formats=list(FORMATS))
            extension = FORMATS[image.format]
            if image.width * image.height > MAX_PIXELS:
                raise BadPhoto("This photo is too large. The limit is 60 megapixels.")
            image = ImageOps.exif_transpose(image)  # turn phone photos the right way up
            if image.mode.startswith("I"):
                # 16-bit grey, as scanners make. A plain convert would turn nearly every shade white.
                image = Image.fromarray((np.asarray(image) / 257).round().clip(0, 255).astype(np.uint8))
            if image.mode != "RGB":
                # Put transparent pictures on white. A plain convert would show whatever colour is hidden there.
                rgba = image.convert("RGBA")
                image = Image.new("RGB", rgba.size, "white")
                image.paste(rgba, mask=rgba.getchannel("A"))
            return image, extension
    except BadPhoto:
        raise
    except Exception as e:  # Pillow raises many kinds of error for damaged files
        raise BadPhoto("This file couldn’t be read. Use a JPEG, PNG or WebP photo.") from e


class Library:
    def __init__(self, folder: Path):
        self.photos = folder / "photos"
        self.thumbs = folder / "thumbs"
        self.photos.mkdir(parents=True, exist_ok=True)
        self.thumbs.mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(folder / "library.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS photos (
                 id INTEGER PRIMARY KEY AUTOINCREMENT, hash TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
                 extension TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL, vector BLOB NOT NULL)"""
        )
        self.vectors = {
            row["id"]: np.frombuffer(row["vector"], dtype=np.float32)
            for row in self.db.execute("SELECT id, vector FROM photos ORDER BY id")
        }
        self.table: tuple[np.ndarray, np.ndarray] | None = None

    def close(self):
        self.db.close()

    def find(self, digest: str) -> dict | None:
        with self.lock:
            row = self.db.execute("SELECT id, name, width, height FROM photos WHERE hash = ?", (digest,)).fetchone()
        return dict(row) if row else None

    def add(self, data: bytes, name: str, image: Image.Image, extension: str, vector: np.ndarray) -> tuple[dict, bool]:
        """Returns the photo, and whether it is new."""
        digest = hashlib.sha256(data).hexdigest()
        thumb = image.copy()
        thumb.thumbnail((THUMB, THUMB))
        with self.lock:
            if found := self.find(digest):
                return found, False
            with self.db:  # undone if a file can't be written
                key = self.db.execute(
                    "INSERT INTO photos (hash, name, extension, width, height, vector) VALUES (?, ?, ?, ?, ?, ?)",
                    (digest, name, extension, *image.size, vector.astype(np.float32).tobytes()),
                ).lastrowid
                thumb.save(self.thumbs / f"{key}.jpg", quality=82)
                (self.photos / f"{key}.{extension}").write_bytes(data)
            self.vectors[key] = vector.astype(np.float32)
            self.table = None
        return {"id": key, "name": name, "width": image.width, "height": image.height}, True

    def delete(self, key: int) -> bool:
        with self.lock:
            path = self.file(key)
            if not path:
                return False
            with self.db:
                self.db.execute("DELETE FROM photos WHERE id = ?", (key,))
            self.vectors.pop(key)
            self.table = None
        for old in (path, self.thumbs / f"{key}.jpg"):
            try:
                old.unlink(missing_ok=True)
            except PermissionError:
                pass  # Windows won't delete a file while it is being sent to a browser
        return True

    def file(self, key: int) -> Path | None:
        with self.lock:
            row = self.db.execute("SELECT extension FROM photos WHERE id = ?", (key,)).fetchone()
        return self.photos / f"{key}.{row['extension']}" if row else None

    def page(self, before: int | None, limit: int) -> dict:
        """Newest first."""
        with self.lock:
            rows = self.db.execute(
                "SELECT id, name, width, height FROM photos WHERE ? IS NULL OR id < ? ORDER BY id DESC LIMIT ?",
                (before, before, limit),
            ).fetchall()
            return {"total": len(self.vectors), "photos": [dict(r) for r in rows]}

    def search(self, vector: np.ndarray, limit: int, skip: int | None = None) -> list[dict]:
        """Compares with every photo. Exact, and quick enough for tens of thousands."""
        with self.lock:
            if not self.vectors:
                return []
            if self.table is None:
                self.table = np.array(list(self.vectors)), np.stack(list(self.vectors.values()))
            keys, table = self.table
            scores = table @ vector
            best = [i for i in np.argsort(-scores, kind="stable")[: limit + 1] if keys[i] != skip][:limit]
            wanted = [int(keys[i]) for i in best]
            marks = ",".join("?" * len(wanted))
            rows = self.db.execute(f"SELECT id, name, width, height FROM photos WHERE id IN ({marks})", wanted)
            details = {row["id"]: dict(row) for row in rows}
        return [{**details[k], "score": round(float(scores[i]), 4)} for k, i in zip(wanted, best)]
