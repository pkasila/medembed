"""Internal core helpers. Public compatibility imports remain in :mod:`medembed.core`."""

import csv
import re
from pathlib import Path

import numpy as np

from .io import digest


def patients(rows):
    return sorted({row["patient"] for row in rows})


def read_csv(path, root, labels):
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["Frontal/Lateral"].strip().lower() != "frontal":
                continue
            location = Path(row["Path"])
            if location.parts[0] in {"CheXpert-v1.0", "CheXpert-v1.0-small"}:
                location = Path(*location.parts[1:])
            match = re.search(r"(?:^|/)patient(\d+)(?:/|$)", location.as_posix())
            if not match:
                raise ValueError(f"No CheXpert patient ID in {location}")
            image = (root / location).resolve()
            if not image.is_relative_to(root) or not image.is_file():
                raise ValueError(f"Image missing or outside data root: {image}")
            targets = []
            for label in labels:
                value = row[label].strip()
                if value not in {"", "-1", "-1.0", "0", "0.0", "1", "1.0"}:
                    raise ValueError(f"Unexpected label {label}={value!r} for {location}")
                targets.append(int(float(value)) if value else -1)
            rows.append({"image": location.as_posix(), "patient": int(match[1]), "y": targets})
    return rows


def sample_patients(pool, seed, size):
    return np.random.default_rng(seed).permutation(pool)[:size]


def one_image_per_patient(rows, seed):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["patient"], []).append(row)
    generator = np.random.default_rng(seed)
    return [
        grouped[patient][generator.integers(len(grouped[patient]))] for patient in sorted(grouped)
    ]


def cache_layout(args, manifest, config):
    if manifest["labels"] != list(config["prompts"]):
        raise ValueError("Manifest label order does not match protocol")
    splits = manifest["splits"]
    train = one_image_per_patient(splits["train"], 320)
    pool = patients(train)
    by_patient = {row["patient"]: row for row in train}
    selected = set()
    batches = {"train": [], "validation": [], "test": []}

    def add_batches(split, rows):
        for offset in range(0, len(rows), args.image_batch):
            batches[split].append(rows[offset : offset + args.image_batch])

    for size in config["sizes"]:
        needed = set()
        for seed in config["seeds"]:
            needed.update(sample_patients(pool, seed, size))
        add_batches("train", [by_patient[patient] for patient in sorted(needed - selected)])
        selected.update(needed)
    add_batches("validation", one_image_per_patient(splits["validation"], 321))
    add_batches("test", splits["test"])
    identity = digest(
        [
            config["model"],
            config["revision"],
            list(config["prompts"].items()),
            manifest,
            args.image_batch,
        ]
    )
    return batches, args.cache / identity / args.device


def shard_path(cache, split, batch):
    return cache / f"{split}-{digest([row['image'] for row in batch])}.npz"


def load_cache(args, config, manifest):
    batches, cache = cache_layout(args, manifest, config)
    with np.load(cache / "prototypes.npz") as prototypes:
        short, descriptive = prototypes["short"], prototypes["descriptive"]
    data = {}
    for split, blocks in batches.items():
        items = [row for batch in blocks for row in batch]
        features = []
        for batch in blocks:
            with np.load(shard_path(cache, split, batch)) as block:
                features.append(block["x"])
        data[split] = (
            np.concatenate(features).astype(np.float64),
            np.array([row["y"] for row in items]),
            np.array([row["patient"] for row in items]),
        )
    return data, short, descriptive
