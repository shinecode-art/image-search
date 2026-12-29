"""Turns pictures and words into vectors that can be compared with each other."""

import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

NAME = "google/siglip2-base-patch16-224"
REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"  # pinned, because stored vectors only match this version
SIZE = 224
WORDS = 64  # the model was trained with text padded to exactly this length


class Model:
    def __init__(self, cache: Path):
        where = {"revision": REVISION, "cache_dir": str(cache)}
        try:  # Once downloaded, start without the internet
            self._load(**where, local_files_only=True)
        except OSError:
            print("Downloading the model (1.5 GB). This happens only once.", flush=True)
            self._load(**where)
        self.lock = threading.Lock()

    def _load(self, **where):
        self.tokenizer = AutoTokenizer.from_pretrained(NAME, **where)
        self.model = AutoModel.from_pretrained(NAME, dtype=torch.float32, **where).eval()

    def images(self, images: list[Image.Image]) -> np.ndarray:
        # The whole picture is squeezed into a square, as in training, so nothing is cropped off
        small = [np.asarray(i.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)) for i in images]
        pixels = torch.from_numpy(np.stack(small)).permute(0, 3, 1, 2).float() / 127.5 - 1
        with self.lock, torch.inference_mode():
            return self._unit(self.model.vision_model(pixel_values=pixels).pooler_output)

    def texts(self, texts: list[str]) -> np.ndarray:
        tokens = self.tokenizer(
            [t.lower() for t in texts], padding="max_length", max_length=WORDS, truncation=True, return_tensors="pt"
        )
        with self.lock, torch.inference_mode():
            return self._unit(self.model.text_model(input_ids=tokens["input_ids"]).pooler_output)

    @staticmethod
    def _unit(vectors: torch.Tensor) -> np.ndarray:
        """Length 1, so a dot product measures how well two of them match."""
        return torch.nn.functional.normalize(vectors, dim=-1).numpy()
