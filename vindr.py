"""Evaluate the fixed CheXpert heads on the VinDr-CXR consensus test."""
import csv
import hashlib
import json
import re

import numpy as np
from PIL import Image

from medembed import average, load_encoder, scores, with_bias, write_json

LABELS = {
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Consolidation": "Consolidation",
    "Edema": "Edema",
    "Pleural Effusion": "Pleural effusion",
}
PREPROCESS = "Modality LUT, padding excluded from 0.5/99.5 percentiles, MONOCHROME1 inversion, 8-bit RGB, BiomedCLIP transform"


def read_labels(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = {name.strip().casefold(): name for name in reader.fieldnames or ()}
        keys = [columns[name.casefold()] for name in LABELS.values()]
        rows = []
        for row in reader:
            image_id = row[columns["image_id"]].strip()
            targets = [row[key].strip() for key in keys]
            if not re.fullmatch(r"[a-f0-9]{32}", image_id) or not all(t in {"0", "1"} for t in targets):
                raise ValueError("Unexpected VinDr image ID or nonbinary consensus label")
            rows.append((image_id, [int(t) for t in targets]))
    if len(rows) != 3000 or len({row[0] for row in rows}) != len(rows):
        raise ValueError("Expected the 3000 unique entries in the official VinDr-CXR test CSV")
    return sorted(rows)


def dicom_image(ds):
    from pydicom.pixels import apply_modality_lut

    raw = ds.pixel_array
    polarity = ds.PhotometricInterpretation
    if raw.ndim != 2 or polarity not in {"MONOCHROME1", "MONOCHROME2"}:
        raise ValueError("Expected a single grayscale DICOM image")
    padding = ds.get("PixelPaddingValue")
    valid = np.ones(raw.shape, dtype=bool)
    if padding is not None:
        bounds = sorted((padding, ds.get("PixelPaddingRangeLimit", padding)))
        valid = (raw < bounds[0]) | (raw > bounds[1])
    pixels = apply_modality_lut(raw, ds).astype(np.float32)
    if not valid.any() or not np.isfinite(pixels[valid]).all():
        raise ValueError("DICOM image has no usable pixel range")
    low, high = np.percentile(pixels[valid], [0.5, 99.5])
    if high <= low:
        raise ValueError("DICOM image has no contrast between the fixed percentiles")
    scaled = np.clip((pixels - low) / (high - low), 0, 1)
    if polarity == "MONOCHROME1":
        scaled = 1 - scaled
    scaled[~valid] = 0
    return Image.fromarray(np.rint(255 * scaled).astype(np.uint8)).convert("RGB")


def evaluate(args, estimate, paired_effect, weights_by_patient, seeds, replicates):
    labels_path = args.root / "annotations" / "image_labels_test.csv"
    paths_dir = args.root / "test"
    if not labels_path.is_file() or not paths_dir.is_dir():
        raise SystemExit(f"VinDr-CXR 1.0.0 test data are missing under {args.root}")
    rows = read_labels(labels_path)
    paths = [paths_dir / f"{image_id}.dicom" for image_id, _ in rows]
    if not all(path.is_file() for path in paths):
        raise SystemExit("At least one annotated VinDr test DICOM is missing")

    import pydicom
    import torch
    from medembed import encode_prompts

    config = json.loads((args.full / "protocol.json").read_text())
    if tuple(config["prompts"]) != tuple(LABELS) or tuple(config["seeds"]) != seeds:
        raise ValueError("Unexpected CheXpert labels or seeds")
    heads_path = args.full / "heads.npz"
    head_keys = [f"{method}_500_{seed}_5" for method in ("text", "random") for seed in seeds]
    with np.load(heads_path) as archive:
        np.testing.assert_array_equal(archive["labels"], list(LABELS))
        heads = {key: archive[key] for key in head_keys}
    model, transform, tokenizer = load_encoder(config, args.device)
    short, _ = encode_prompts(model, tokenizer, config, args.device)
    identifiers, batches = [], []
    for offset in range(0, len(paths), 8):
        images = []
        for path in paths[offset:offset + 8]:
            ds = pydicom.dcmread(path)
            identifiers.append(str(ds.get("PatientID") or "").strip())
            try:
                images.append(transform(dicom_image(ds)))
            except (ValueError, RuntimeError, NotImplementedError) as exc:
                raise ValueError(f"Could not preprocess {path.name}: {exc}") from exc
        with torch.inference_mode():
            batches.append(model.encode_image(torch.stack(images).to(args.device), normalize=True).cpu().numpy())
    x = np.concatenate(batches).astype(np.float64)
    x_bias = with_bias(x)
    y = np.asarray([targets for _, targets in rows])
    if not ((y == 0).any(axis=0) & (y == 1).any(axis=0)).all():
        raise ValueError("Each external label must have positive and negative examples")
    groups = identifiers if all(identifiers) else [image_id for image_id, _ in rows]
    unit = "patient" if all(identifiers) else "image"
    weights = weights_by_patient(groups, y)
    logits = {key: x_bias @ head for key, head in heads.items()}
    logits["zero_shot"] = x @ short.T
    effect = paired_effect(y, weights, [logits[key] for key in head_keys[:len(seeds)]],
                           [logits[key] for key in head_keys[len(seeds):]])
    results = {}
    for key, predictions in logits.items():
        per_label = scores(y, predictions, with_auc=True)
        results[key] = {"macro_ap": average(per_label, "ap"), "macro_auroc": average(per_label, "auroc"),
                        "by_label": dict(zip(LABELS, per_label))}
    values = {
        "dataset": "VinDr-CXR 1.0.0 official consensus test",
        "preprocessing": PREPROCESS, "label_mapping": LABELS, "images": len(y),
        "bootstrap_unit": unit, "bootstrap_groups": len(set(groups)), "bootstrap_requested": replicates,
        "model_revision": config["revision"], "heads_sha256": hashlib.sha256(heads_path.read_bytes()).hexdigest(),
        "labels_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
        "primary": estimate(effect.mean(axis=1)), "results": results,
        "mean_macro_ap": {
            method: float(np.mean([results[f"{method}_500_{s}_5"]["macro_ap"] for s in seeds]))
            for method in ("text", "random")
        },
    }
    values["mean_macro_ap"]["zero_shot"] = results["zero_shot"]["macro_ap"]
    write_json(args.output / "metrics.json", values)
    print(json.dumps(values["primary"]))
