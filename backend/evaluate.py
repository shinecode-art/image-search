"""Measures how often a search finds the right photo, using the public Crossmodal-3600 set.

    python evaluate.py <captions.zip> <images.tgz> [number of photos]

Both files are linked from https://google.github.io/crossmodal-3600/
"""

import io
import json
import random
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from app.model import Model

LANGUAGES = {"en": "English", "id": "Indonesian", "zh": "Chinese", "hi": "Hindi"}


def main(captions: str, images: str, count: int = 500):
    with zipfile.ZipFile(captions) as z:
        rows = [json.loads(line) for line in z.open("captions.jsonl")]
    rows = [r for r in rows if all(language in r for language in LANGUAGES)]
    rows = random.Random(1).sample(sorted(rows, key=lambda r: r["image/key"]), count)
    order = {r["image/key"]: i for i, r in enumerate(rows)}

    model = Model(Path(__file__).parents[1] / "data" / "models")
    vectors = np.zeros((count, 768), dtype=np.float32)
    done, spent = 0, 0.0
    with tarfile.open(images) as tar:
        for member in tar:
            place = order.get(Path(member.name).stem)
            if place is None or not member.isfile():
                continue
            image = Image.open(io.BytesIO(tar.extractfile(member).read())).convert("RGB")
            start = time.perf_counter()
            vectors[place] = model.images([image])[0]
            spent += time.perf_counter() - start
            done += 1
    if done != count:
        sys.exit(f"Only {done} of {count} photos were found in {images}")
    print(f"{count} photos, {spent / count * 1000:.0f} ms each")

    for language, name in LANGUAGES.items():
        texts = [r[language]["caption"][0] for r in rows]
        asked = np.concatenate([model.texts(texts[i : i + 16]) for i in range(0, count, 16)])
        scores = asked @ vectors.T
        right = np.diag(scores)
        rank = (scores > right[:, None]).sum(axis=1)
        wrong = scores[~np.eye(count, dtype=bool)]
        found = "  ".join(f"top {k}: {(rank < k).mean():.0%}" for k in (1, 5, 24))
        print(f"{name:<11} {found}")
        print(f"            right photo's score, lowest 5% / middle: {np.percentile(right, 5):.3f} / {np.median(right):.3f}"
              f"   other photos, middle / highest 1%: {np.median(wrong):.3f} / {np.percentile(wrong, 99):.3f}")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
