"""VNOnDB Word-level dataset and batching.

TSV columns: image, text. Image paths are relative to data_dir.
Vocabulary JSON: {'itos': ['<PAD>','<SOS>','<EOS>','<UNK>',...], 'stoi': {...}}
"""
from __future__ import annotations

import csv
import json
from functools import partial
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset


class WordVocabulary:
    def __init__(self, vocab_path: str | Path):
        with open(vocab_path, encoding="utf-8") as f:
            payload = json.load(f)
        self.itos = list(payload["itos"])
        self.stoi = {str(k): int(v) for k, v in payload["stoi"].items()}
        if len(self.itos) != len(set(self.itos)):
            raise ValueError("Vocabulary contains duplicate tokens")
        if any(self.stoi.get(token) != i for i, token in enumerate(self.itos)):
            raise ValueError("stoi and itos are inconsistent")
        self.pad_id = self.stoi["<PAD>"]
        self.sos_id = self.stoi["<SOS>"]
        self.eos_id = self.stoi["<EOS>"]
        self.unk_id = self.stoi["<UNK>"]

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, *, strict: bool = True) -> list[int]:
        text = unicodedata.normalize("NFC", text)
        missing = sorted(set(text) - set(self.stoi))
        if strict and missing:
            raise ValueError(f"Characters not covered by vocabulary: {missing!r}")
        return [self.sos_id] + [self.stoi.get(c, self.unk_id) for c in text] + [self.eos_id]

    def decode(self, ids: list[int] | torch.Tensor) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        out: list[str] = []
        for idx in ids:
            idx = int(idx)
            if idx == self.eos_id:
                break
            if idx in (self.pad_id, self.sos_id):
                continue
            out.append(self.itos[idx])
        return "".join(out)


def resize_pad_grayscale(path: str | Path, height: int = 64, width: int = 256, margin: int = 3) -> torch.Tensor:
    """Preserve aspect ratio, fit image inside white canvas; output [1,H,W] in [0,1]."""
    if height <= 2 * margin or width <= 2 * margin:
        raise ValueError("Canvas too small for margin")
    with Image.open(path) as source:
        gray = ImageOps.exif_transpose(source).convert("L")
        if gray.width < 1 or gray.height < 1:
            raise ValueError(f"Invalid image dimensions: {path}")
        scale = min((width - 2 * margin) / gray.width, (height - 2 * margin) / gray.height)
        new_w = max(1, min(width - 2 * margin, round(gray.width * scale)))
        new_h = max(1, min(height - 2 * margin, round(gray.height * scale)))
        resized = gray.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
        canvas = Image.new("L", (width, height), color=255)
        canvas.paste(resized, ((width - new_w) // 2, (height - new_h) // 2))
        arr = np.array(canvas, dtype=np.float32, copy=True) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


class VNOnDBWordDataset(Dataset):
    def __init__(self, data_dir: str | Path, split: str, vocab: WordVocabulary,
                 height: int = 64, width: int = 256, margin: int = 3,
                 strict_vocab: bool = True, verify_paths: bool = False):
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Invalid split: {split}")
        self.data_dir = Path(data_dir)
        self.split = split
        self.vocab = vocab
        self.height = height
        self.width = width
        self.margin = margin
        self.strict_vocab = strict_vocab
        tsv = self.data_dir / f"{split}.tsv"
        with tsv.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            if not reader.fieldnames or not {"image", "text"}.issubset(reader.fieldnames):
                raise ValueError(f"TSV must contain image and text columns: {tsv}")
            self.samples = []
            for row_number, row in enumerate(reader, start=2):
                image_rel = (row.get("image") or "").strip()
                label = unicodedata.normalize("NFC", row.get("text") or "")
                if not image_rel or not label:
                    raise ValueError(f"Empty image path or label: {tsv}:{row_number}")
                image_path = (self.data_dir / image_rel).resolve()
                if not image_path.is_relative_to(self.data_dir.resolve()):
                    raise ValueError(f"Image path escapes data dir: {image_rel}")
                self.samples.append((image_path, label))
        if verify_paths:
            missing = [str(p) for p, _ in self.samples if not p.is_file()]
            if missing:
                raise FileNotFoundError(f"{len(missing)} missing images; first: {missing[:3]}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_path, label = self.samples[index]
        image = resize_pad_grayscale(image_path, self.height, self.width, self.margin)
        ids = self.vocab.encode(label, strict=self.strict_vocab)
        return {"images": image, "tokens": torch.tensor(ids, dtype=torch.long),
                "raw_texts": label, "image_paths": str(image_path)}


def word_collate_fn(items: list[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    images = torch.stack([item["images"] for item in items], dim=0)
    longest = max(item["tokens"].numel() for item in items)
    tokens = torch.full((len(items), longest), pad_id, dtype=torch.long)
    for row, item in enumerate(items):
        tokens[row, :item["tokens"].numel()] = item["tokens"]
    return {"images": images, "tokens": tokens,
            "decoder_input": tokens[:, :-1].contiguous(),
            "target": tokens[:, 1:].contiguous(),
            "raw_texts": [item["raw_texts"] for item in items],
            "image_paths": [item["image_paths"] for item in items]}


def make_word_loader(data_dir: str | Path, split: str, vocab: WordVocabulary,
                     batch_size: int = 2, num_workers: int = 0,
                     height: int = 64, width: int = 256,
                     strict_vocab: bool = True, verify_paths: bool = False) -> DataLoader:
    dataset = VNOnDBWordDataset(data_dir, split, vocab, height=height, width=width,
                                strict_vocab=strict_vocab, verify_paths=verify_paths)
    return DataLoader(dataset, batch_size=batch_size, shuffle=(split == "train"),
                      num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                      collate_fn=partial(word_collate_fn, pad_id=vocab.pad_id))
