"""Load the preserved examples for the manuscript and defence slides."""

import hashlib
import json
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw


MANIFEST = "encoder-finetuning/manifest.json"
PREDICTIONS = "encoder-finetuning/predictions.npz"
PROTOCOL = "encoder-finetuning/protocol.json"
ANNOTATIONS = "chestxdet-corrected/annotations.json"
CHEXPERT_EXAMPLE_INDICES = (37, 71)
CHESTXDET_IMAGES = ("40797.png", "62137.png")
RUSSIAN_LABELS = ("Ателектаз", "Кардиомегалия", "Консолидация", "Отёк", "Плевральный выпот")


def mark_crop(image, resized_size, crop):
    box = tuple(
        round(value * image.size[axis] / resized_size[axis])
        for axis, value in zip((0, 1, 0, 1), crop, strict=True)
    )
    left, top, right, bottom = box
    inside = Image.new("L", image.size)
    ImageDraw.Draw(inside).rectangle((left, top, right - 1, bottom - 1), fill=255)
    shaded = Image.blend(image, Image.new("RGB", image.size), .55)
    marked = Image.composite(image, shaded, inside)
    ImageDraw.Draw(marked).rectangle((left, top, right - 1, bottom - 1), outline="#FFD066", width=3)
    return marked


def highlight_effusion(image, polygons):
    mask = Image.new("L", image.size)
    draw_mask = ImageDraw.Draw(mask)
    for polygon in polygons:
        draw_mask.polygon([tuple(point) for point in polygon], fill=255)
    amber = Image.new("RGB", image.size, "#FFD066")
    inside = Image.blend(image, amber, .36)
    outside = Image.blend(image, Image.new("RGB", image.size), .43)
    highlighted = Image.composite(inside, outside, mask)
    outline = ImageDraw.Draw(highlighted)
    for polygon in polygons:
        points = [tuple(point) for point in polygon]
        outline.line(points + points[:1], fill="#FFD066", width=9, joint="curve")
    left, top, right, bottom = mask.getbbox()
    margin = round(min(image.size) * .045)
    zoom = highlighted.crop((max(0, left - margin), max(0, top - margin),
                             min(image.width, right + margin), min(image.height, bottom + margin)))
    return highlighted, zoom


def chestxdet_panels(cases):
    positive, negative = cases
    return (
        (positive["image"], f"{positive['name']} · выпот размечен"),
        (positive["zoom"], "Увеличено · контуры выпота"),
        (negative["image"], f"{negative['name']} · метки выпота нет"),
    )


def load_examples(runs):
    manifest = json.loads((runs / MANIFEST).read_text())
    protocol = json.loads((runs / PROTOCOL).read_text())
    repeat = protocol["seeds"].index(17)
    annotation_bytes = (runs / ANNOTATIONS).read_bytes()
    if hashlib.sha256(annotation_bytes).hexdigest() != protocol["external_annotations_sha256"]:
        raise ValueError("The ChestX-Det annotations differ from those used in the experiment.")
    annotations = {item["file_name"]: item for item in json.loads(annotation_bytes)}
    if manifest["labels"] != [
        "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"
    ]:
        raise ValueError("Unexpected label order in the saved examples.")

    def read_image(record):
        data = (runs.parent / record["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"Example image differs from the experiment: {record['image']}")
        with Image.open(BytesIO(data)) as image:
            return image.convert("RGB")

    external = manifest["splits"]["external"]
    external_indices = {record["image"]: index for index, record in enumerate(external)}

    with np.load(runs / PREDICTIONS, allow_pickle=False) as predictions:
        expert_cases = []
        for index in CHEXPERT_EXAMPLE_INDICES:
            expert = manifest["splits"]["expert"][index]
            labels = predictions["expert_y"][index].tolist()
            if labels != expert["y"]:
                raise ValueError("The CheXpert example labels differ between saved results.")
            scores = predictions["expert_partial_text"][repeat, index].tolist()
            rows = [
                {"label": label, "logit": score, "positive": bool(target)}
                for label, score, target in zip(RUSSIAN_LABELS, scores, labels, strict=True)
            ]
            original = read_image(expert)
            width, height = original.size
            short = min(width, height)
            resized = original.resize((224 * width // short, 224 * height // short),
                                      Image.Resampling.BICUBIC)
            left, top = (round((dimension - 224) / 2) for dimension in resized.size)
            crop = (left, top, left + 224, top + 224)
            expert_cases.append({
                "marked": mark_crop(original, resized.size, crop),
                "cropped": resized.crop(crop),
                "rows": rows,
                "path": expert["path"],
            })
        cases = []
        paths = []
        for name in CHESTXDET_IMAGES:
            index = external_indices[name]
            record = external[index]
            targets = predictions["external_y"][index].tolist()
            if targets != record["y"]:
                raise ValueError(f"The ChestX-Det example labels differ: {name}")
            annotation = annotations[name]
            polygons = [polygon for label, polygon in
                        zip(annotation["syms"], annotation["polygons"], strict=True)
                        if label == "Effusion"]
            if bool(polygons) != bool(targets[-1]):
                raise ValueError(f"The ChestX-Det example contours and labels differ: {name}")
            image = read_image(record)
            zoom = None
            if polygons:
                image, zoom = highlight_effusion(image, polygons)
            cases.append({
                "name": name,
                "image": image,
                "zoom": zoom,
                "polygons": polygons,
                "logit": float(predictions["external_partial_text"][repeat, index, -1]),
                "positive": bool(targets[-1]),
            })
            paths.append(record["path"])
    if [case["positive"] for case in cases] != [True, False] or cases[0]["logit"] >= cases[1]["logit"]:
        raise ValueError("The ChestX-Det examples no longer illustrate a ranking error.")
    return expert_cases, cases, paths
