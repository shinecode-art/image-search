import hashlib
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .library import BadPhoto, Library, open_photo

ROOT = Path(__file__).parents[2]
MAX_BYTES = 30 * 1024 * 1024
RESULTS = 24
# Below this, a photo usually doesn't show what was typed. Measured with evaluate.py.
GOOD_MATCH = 0.07


async def photo_body(request: Request) -> bytes:
    """Reads the photo sent as the request body, and stops as soon as it is too big."""
    data = bytearray()
    async for part in request.stream():
        data += part
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "This photo is too large. The limit is 30 MB.")
    return bytes(data)


Body = Annotated[bytes, Depends(photo_body)]


def create_app(load_model, folder: Path, pages: Path = ROOT / "frontend" / "dist", demo: bool = False) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.library = Library(folder)
        app.state.model = await run_in_threadpool(load_model)
        yield
        app.state.library.close()

    app = FastAPI(title="Image search", lifespan=lifespan)

    @app.middleware("http")
    async def protect(request: Request, call_next):
        # Photos are private, so other websites open in the same browser must not be able to change them
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Requests from other sites are not allowed."}, 403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        return response

    hosts = os.environ.get("ALLOWED_HOSTS", "127.0.0.1,localhost").split(",")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    @app.exception_handler(BadPhoto)
    async def bad_photo(request: Request, error: BadPhoto):
        return JSONResponse({"detail": str(error)}, 422)

    credits = folder / "credits.json"
    info = {"demo": demo, "credits": json.loads(credits.read_text("utf-8")) if credits.is_file() else {}}

    def not_in_demo():
        if demo:
            raise HTTPException(403, "Photos can’t be added or deleted in this demo.")

    @app.get("/api/info")
    def about():
        return info

    @app.get("/api/photos")
    def photos(before: int | None = None, limit: Annotated[int, Query(ge=1, le=200)] = 60):
        return app.state.library.page(before, limit)

    @app.post("/api/photos", dependencies=[Depends(not_in_demo)])
    async def add(data: Body, name: Annotated[str, Query(max_length=300)] = "Photo"):
        def work():
            library = app.state.library
            if found := library.find(hashlib.sha256(data).hexdigest()):
                return {"photo": found, "new": False}
            image, extension = open_photo(data)
            photo, new = library.add(data, name, image, extension, app.state.model.images([image])[0])
            return {"photo": photo, "new": new}

        return await run_in_threadpool(work)

    @app.delete("/api/photos/{key}", status_code=204, dependencies=[Depends(not_in_demo)])
    def delete(key: int):
        if not app.state.library.delete(key):
            raise HTTPException(404, "This photo has already been deleted.")

    @app.get("/api/search")
    def search(q: Annotated[str, Query(max_length=300)]):
        text = q.strip()
        if not text:
            raise HTTPException(422, "Type what you are looking for.")
        found = app.state.library.search(app.state.model.texts([text])[0], RESULTS)
        return {"photos": [{**p, "good": p["score"] >= GOOD_MATCH} for p in found]}

    @app.post("/api/search")
    async def search_by_photo(data: Body):
        def work():
            image, _ = open_photo(data)
            return {"photos": app.state.library.search(app.state.model.images([image])[0], RESULTS)}

        return await run_in_threadpool(work)

    @app.get("/api/photos/{key}/similar")
    def similar(key: int):
        library = app.state.library
        vector: np.ndarray | None = library.vectors.get(key)
        if vector is None:
            raise HTTPException(404, "This photo has been deleted.")
        return {"photos": library.search(vector, RESULTS, skip=key)}

    @app.get("/api/photos/{key}/{size}")
    def picture(key: int, size: str):
        library = app.state.library
        path = library.file(key)
        if size == "thumb" and path:
            path = library.thumbs / f"{key}.jpg"
        if size not in ("thumb", "full") or not path or not path.is_file():
            raise HTTPException(404, "Photo not found.")
        # Ids are never used twice, so a picture never changes
        return FileResponse(path, headers={"Cache-Control": "private, max-age=31536000, immutable"})

    if pages.is_dir():
        app.mount("/", StaticFiles(directory=pages, html=True))
    return app


def real_app() -> FastAPI:
    folder = Path(os.environ.get("DATA_DIR", ROOT / "data"))

    def load():
        from .model import Model  # PyTorch is slow to import, and the tests don't need it

        return Model(Path(os.environ.get("MODEL_DIR", folder / "models")))

    return create_app(load, folder, demo=os.environ.get("DEMO") == "1")
