"""Build the editable defence slides and their PDF from saved experiment results."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from copy import deepcopy
from io import BytesIO
from math import ceil, floor
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from ..paths import project_root
from .examples import chestxdet_panels, load_examples
from .write_finetuning_report import METHODS, num

FONT = "Times New Roman"
INK = "202A36"
MUTED = "526577"
BLUE = "274D79"
RUST = "9A5423"
LINE = "B7CAE0"
PALE = "EDF3F9"
WHITE = "FFFFFF"


def person_count(value):
    return f"{value:,}".replace(",", "\u00a0")


def interval(bounds):
    return "[" + "; ".join(num(bound, signed=True) for bound in bounds) + "]"


def load_run(runs, name):
    return json.loads((runs / (name + ".json")).read_text(encoding="utf-8"))


def contrast_rows(data):
    return {(row["dataset"], row["contrast"]): row for row in data["contrasts"]}


def primary_scores(results, comparison):
    return [
        mean(
            row["macro_ap"]
            for row in results
            if row["method"] == method
            and row["size"] == comparison["size"]
            and row["epoch"] == comparison["epoch"]
        )
        for method in ("random", "text")
    ]


class Slides:
    def __init__(self, template):
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE, MSO_SHAPE_TYPE
        from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
        from pptx.util import Inches, Pt

        self.deck = Presentation(template)
        self.deck.core_properties.subject = "Защита курсовой работы"
        self.frame = self.deck.slides[1]
        self.frame_shapes = tuple(self.frame.shapes)
        self.frame_used = False
        self.inches = Inches
        self.pt = Pt
        self.rgb = RGBColor.from_string
        self.shape = MSO_SHAPE
        self.picture_type = MSO_SHAPE_TYPE.PICTURE
        self.connector = MSO_CONNECTOR
        self.anchor = MSO_ANCHOR
        self.align = PP_ALIGN

    def copy_design(self, source, shapes):
        slide = self.deck.slides.add_slide(source.slide_layout)
        background = source._element.cSld.bg
        if background is not None:
            slide._element.cSld.insert(0, deepcopy(background))
        for shape in shapes:
            if shape.shape_type == self.picture_type:
                # The new slide must own its relationship to the crest.
                slide.shapes.add_picture(
                    BytesIO(shape.image.blob), shape.left, shape.top, shape.width, shape.height
                )
            else:
                slide.shapes._spTree.insert_element_before(deepcopy(shape._element), "p:extLst")
        return slide

    def page(self, title, subtitle=None):
        if self.frame_used:
            slide = self.copy_design(self.frame, self.frame_shapes)
        else:
            slide = self.frame
            self.frame_used = True

        labels = {"Slide title": title, "Page number": f"{len(self.deck.slides):02d}"}
        for shape in slide.shapes:
            if shape.name in labels:
                shape.text_frame.paragraphs[0].runs[0].text = labels[shape.name]
        if subtitle:
            self.text(slide, 0.72, 1.43, 11.9, subtitle, 20, color=MUTED)
        return slide

    def text(self, slide, x, y, w, content, size=21, *, color=INK, bold=False, center=False):
        lines = content.count("\n") + 1
        height = max(0.42, lines * size * 1.22 / 72 + 0.14)
        textbox = slide.shapes.add_textbox(*map(self.inches, (x, y, w, height)))
        frame = textbox.text_frame
        frame.word_wrap = False
        frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
        frame.text = content
        for paragraph in frame.paragraphs:
            paragraph.font.name = FONT
            paragraph.font.size = self.pt(size)
            paragraph.font.bold = bold
            paragraph.font.color.rgb = self.rgb(color)
            paragraph.space_after = paragraph.space_before = self.pt(0)
            if center:
                paragraph.alignment = self.align.CENTER
        return textbox

    def rectangle(self, slide, x, y, w, h, fill=PALE, *, kind=None):
        shape = slide.shapes.add_shape(
            kind or self.shape.RECTANGLE, *map(self.inches, (x, y, w, h))
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = self.rgb(fill)
        shape.line.fill.background()
        shape._element.xpath("./p:style/a:effectRef")[0].set("idx", "0")
        return shape

    def rule(self, slide, x1, y1, x2, y2, *, color=LINE, width=1):
        line = slide.shapes.add_connector(
            self.connector.STRAIGHT, *map(self.inches, (x1, y1, x2, y2))
        )
        line.line.color.rgb = self.rgb(color)
        line.line.width = self.pt(width)
        line._element.xpath("./p:style/a:effectRef")[0].set("idx", "0")

    def foot(self, slide, content):
        self.text(slide, 0.72, 6.43, 11.9, content, 17, color=MUTED)

    def picture(self, slide, image, x, y, w, h):
        width, height = image.size
        scale = min(w / width, h / height)
        picture_width, picture_height = width * scale, height * scale
        stream = BytesIO()
        image.save(stream, format="PNG")
        stream.seek(0)
        slide.shapes.add_picture(
            stream, self.inches(x + (w - picture_width) / 2),
            self.inches(y + (h - picture_height) / 2),
            self.inches(picture_width), self.inches(picture_height),
        )

    def note(self, slide, duration, content):
        slide.notes_slide.notes_text_frame.text = f"{duration}\n{content}"

    def table(self, slide, y, widths, headers, rows, *, x=0.72, row_height=0.71, size=17):
        data = [headers, *rows]
        table = slide.shapes.add_table(
            len(data),
            len(headers),
            self.inches(x),
            self.inches(y),
            self.inches(sum(widths)),
            self.inches(len(data) * row_height),
        ).table
        table.first_row = table.horz_banding = False
        for column, width in zip(table.columns, widths, strict=True):
            column.width = self.inches(width)
        for i, row in enumerate(data):
            for j, value in enumerate(row):
                cell = table.cell(i, j)
                cell.fill.solid()
                cell.fill.fore_color.rgb = self.rgb(BLUE if i == 0 else (WHITE if i % 2 else PALE))
                cell.margin_left = cell.margin_right = self.inches(0.13)
                cell.vertical_anchor = self.anchor.MIDDLE
                cell.text = str(value)
                for paragraph in cell.text_frame.paragraphs:
                    paragraph.font.name = FONT
                    paragraph.font.size = self.pt(size)
                    paragraph.font.bold = i == 0
                    paragraph.font.color.rgb = self.rgb(WHITE if i == 0 else INK)
                    if j:
                        paragraph.alignment = self.align.CENTER
        return table

    def intervals(self, slide, rows, ticks, *, first_y=2.77, row_gap=1.04):
        """Draw a shared axis and editable confidence intervals."""
        left, right = 3.0, 8.8
        bottom = first_y + (len(rows) - 1) * row_gap + 0.56

        def project(value):
            return left + (value - ticks[0]) / (ticks[-1] - ticks[0]) * (right - left)

        self.text(slide, left, 1.96, right - left, "Разность macro-AP", 16, color=MUTED)
        self.text(slide, 9.13, 1.96, 3.44, "Оценка и 95% ДИ", 16, color=MUTED)
        for tick in ticks:
            x = project(tick)
            self.rule(slide, x, first_y - 0.37, x, bottom, color=MUTED if tick == 0 else LINE)
            tick_text = "0" if tick == 0 else num(tick, 2, signed=True)
            self.text(slide, x - 0.39, bottom + 0.11, 0.78, tick_text, 14, center=True)
        for i, (label, estimate, bounds, color) in enumerate(rows):
            y = first_y + i * row_gap
            low, high = map(project, bounds)
            self.text(slide, 0.72, y - 0.18, 2.22, label, 20, bold=True)
            self.rule(slide, low, y, high, y, color=color, width=2.8)
            for x in (low, high):
                self.rule(slide, x, y - 0.105, x, y + 0.105, color=color, width=2)
            self.rectangle(
                slide,
                project(estimate) - 0.075,
                y - 0.075,
                0.15,
                0.15,
                fill=color,
                kind=self.shape.OVAL,
            )
            self.text(
                slide, 9.13, y - 0.19, 3.45, num(estimate, signed=True), 19, bold=True, color=color
            )
            self.text(slide, 9.13, y + 0.16, 3.45, interval(bounds), 15, color=MUTED)


def add_opening(slides, primary, manifest):
    text = slides.text
    slide = slides.deck.slides[0]
    slides.note(
        slide,
        "0:20",
        "Я исследовал адаптацию BiomedCLIP для анализа рентгенограмм. Сначала сравнил "
        "начальные веса классификатора, затем проверил, как меняется результат "
        "при дообучении последнего блока и на другом наборе снимков.",
    )

    slide = slides.page("Цель и задачи исследования")
    text(slide, 0.72, 1.55, 11.9, "Цель", 22, color=BLUE, bold=True)
    text(
        slide,
        0.72,
        2.02,
        11.9,
        "Оценить влияние текстовой инициализации и частичной настройки BiomedCLIP\n"
        "на ранжирование фронтальных снимков при неполной разметке и малой выборке.",
        23,
    )
    slides.rule(slide, 0.72, 3.24, 12.61, 3.24)
    text(slide, 0.72, 3.49, 11.9, "Задачи", 22, color=BLUE, bold=True)
    text(
        slide,
        0.72,
        4.02,
        11.9,
        "1. Рассмотреть подходы к адаптации мультимодальных моделей.\n"
        "2. Подготовить разбиения по пациентам и описать учёт меток и затрат на подбор.\n"
        "3. Сравнить инициализации при фиксированном энкодере и проверить устойчивость.\n"
        "4. Сопоставить четыре варианта адаптации с AdamW.\n"
        "5. Оценить неопределённость на двух наборах и вычислительные затраты.",
        20,
    )
    slides.note(
        slide,
        "0:29",
        "Цель работы – оценить эффект текстовой инициализации и частичной настройки "
        "при неполной разметке и малой выборке. Для этого я подготовил разбиения по пациентам, "
        "сравнил варианты обучения, оценил неопределённость, затраты и перенос на другой набор.",
    )

    slide = slides.page("Объект, предмет и гипотезы")
    entries = (
        (1.53, "Объект", "Мультимодальные модели анализа медицинских изображений."),
        (
            2.28,
            "Предмет",
            "Текстовая инициализация классификатора и частичная настройка BiomedCLIP\n"
            "при неполной многометочной разметке рентгенограмм.",
        ),
        (
            3.48,
            "Гипотеза 1",
            f"При {primary['size']} пациентах на повтор и пяти эпохах SGD текстовый старт\n"
            "даёт более высокую macro-AP, чем случайный, при фиксированном\n"
            "энкодере и равных нормах начальных весов.",
        ),
        (
            4.72,
            "Гипотеза 2",
            "При обучении с AdamW эффект дообучения последнего блока на macro-AP\n"
            "зависит от инициализации классификатора.",
        ),
    )
    for y, label, explanation in entries:
        text(slide, 0.72, y, 2.12, label, 21, color=BLUE, bold=True)
        text(slide, 3.0, y, 9.6, explanation, 20)
    slides.foot(slide, "Macro-AP – среднее значений average precision по признакам.")
    slides.note(
        slide,
        "0:31",
        "Первая гипотеза касается преимущества текстовой инициализации при фиксированном "
        "энкодере и равных нормах весов. Вторая проверяет, меняется ли эффект дообучения "
        "при смене инициализации. Основная метрика – средняя AP по признакам.",
    )

    split = manifest["splits"]
    validation_pool = len({row["patient"] for row in split["validation"]})
    validation = person_count(validation_pool)
    training_pool = len({row["patient"] for row in split["train"]})
    selection_pool = person_count(training_pool + validation_pool)
    experts = person_count(len({row["patient"] for row in split["expert"]}))
    images = person_count(len(split["expert"]))
    external = person_count(len(split["external"]))
    slide = slides.page(
        "Как разделены данные", "CheXpert · пять признаков · группы пациентов не пересекаются"
    )
    cards = [
        ("Обучение", person_count(primary["size"]), "пациентов на повтор\nв основном сравнении"),
        ("Подбор настроек", validation, "пациента внутренней валидации\nпо одному снимку"),
        ("Экспертная оценка", images, f"снимка от {experts} пациентов"),
    ]
    for i, (heading, count, detail) in enumerate(cards):
        x = 0.72 + 4.03 * i
        slides.rectangle(slide, x, 2.08, 3.83, 2.71)
        text(slide, x + 0.22, 2.36, 3.4, heading, 18, bold=True)
        text(slide, x + 0.22, 2.91, 3.4, count, 37, color=BLUE, bold=True)
        text(slide, x + 0.22, 3.84, 3.4, detail, 16, color=MUTED)
    text(
        slide,
        0.72,
        5.06,
        11.9,
        f"AdamW · {person_count(training_pool)} уникальных пациентов на обучение · "
        f"{selection_pool} вместе с подбором",
        20,
    )
    text(
        slide,
        0.72,
        5.63,
        11.9,
        f"ChestX-Det · {external} снимка · четыре общих признака",
        23,
        bold=True,
    )
    slides.foot(slide, "CheXpert – Irvin и соавт. (2019). ChestX-Det – Liu, Lian и Yu (2020).")
    slides.note(
        slide,
        "0:36",
        "В CheXpert пациенты в обучении, подборе настроек и экспертной оценке не пересекаются. "
        f"В основном сравнении было по {primary['size']} пациентов на повтор. "
        f"На экспертной выборке оценивались {images} снимка от {experts} пациентов, "
        f"на ChestX-Det – {external} снимка по четырём общим признакам.",
    )

    slide = slides.page("Как текст задаёт начальные веса")
    for y, first, second, third in [
        (
            1.91,
            ("Рентгенограмма", "Вход 224 × 224"),
            ("Визуальный энкодер", "BiomedCLIP"),
            ("Представление", "512 компонент"),
        ),
        (
            3.74,
            ("Описания признака", "«Есть» / «нет»"),
            ("Текстовый энкодер", "BiomedCLIP"),
            ("Начальный вес", "Разность векторов"),
        ),
    ]:
        for x, (heading, body) in zip((0.72, 3.66, 6.60), (first, second, third), strict=True):
            slides.rectangle(slide, x, y, 2.60, 1.32)
            text(slide, x + 0.12, y + 0.23, 2.36, heading, 15, center=True, bold=True)
            text(slide, x + 0.12, y + 0.69, 2.36, body, 15, center=True, color=MUTED)
        for x in (3.33, 6.27, 9.21):
            text(slide, x, y + 0.42, 0.32, "→", 22, center=True, color=BLUE)
    slides.rectangle(slide, 9.55, 1.91, 3.06, 3.15, BLUE)
    text(slide, 9.68, 2.96, 2.81, "Классификатор", 22, center=True, color=WHITE, bold=True)
    text(slide, 9.68, 3.52, 2.81, "Пять оценок", 17, center=True, color=WHITE)
    text(
        slide, 0.72, 5.70, 11.89, "При обучении неизвестные и неопределённые метки маскируются.", 20
    )
    slides.foot(slide, "BiomedCLIP описан в работе Zhang и соавт. (2023).")
    slides.note(
        slide,
        "0:34",
        "Визуальный энкодер даёт вектор снимка из 512 компонент. Для каждого признака "
        "текстовый энкодер обрабатывает два описания – с признаком и без него. Разность "
        "векторов задаёт начальный вес. При обучении учитываются только известные метки.",
    )


def add_chexpert_example(slides, example, *, title, panel, takeaway, duration, notes):
    slide = slides.page(title, f"CheXpert · рис. 2.1, {panel}")
    rows = example["rows"]
    for x, image, label in ((.72, example["marked"], "Область входа модели"),
                            (3.84, example["cropped"], "Вход 224 × 224")):
        slides.text(slide, x, 1.98, 2.84, label, 19, bold=True, center=True)
        slides.picture(slide, image, x, 2.43, 2.84, 3.0)
    for x in (3.55, 6.67):
        slides.text(slide, x, 3.64, .30, "→", 20, center=True, color=BLUE)
    table = slides.table(
        slide, 1.98, (2.52, 1.03, 2.07), ("Признак", "Логит", "Метка эксперта"),
        [(r["label"], num(r["logit"], 3), "Есть" if r["positive"] else "Нет") for r in rows],
        x=6.99, row_height=.59, size=19,
    )
    for cell in table.iter_cells():
        cell.margin_left = cell.margin_right = slides.inches(.07)
    for i, row in enumerate(rows, 1):
        if row["positive"]:
            for cell in table.rows[i].cells:
                cell.fill.fore_color.rgb = slides.rgb("DDEEEB")
            table.cell(i, 2).text_frame.paragraphs[0].font.bold = True
    slides.text(slide, .72, 5.76, 11.9, takeaway, 22)
    slides.foot(slide, "Рамка показывает область обрезки. В центре — вход модели до нормализации.")
    slides.note(slide, duration, notes)


def add_experiment_design(slides, tune, protocol):
    text = slides.text
    slide = slides.page(
        "План экспериментов",
        "Серия 1 · SGD · сравнение начальных весов при фиксированном энкодере",
    )
    text(slide, 0.72, 1.98, 11.9, "Серия 2 · AdamW · план 2 × 2", 21, color=BLUE, bold=True)
    slides.table(
        slide,
        2.48,
        (4.1, 3.9, 3.89),
        ("Энкодер", "Случайные веса", "Текстовые веса"),
        [
            ("Фиксированный", "Классификатор", "Классификатор"),
            ("Дообучаемый", "Классификатор + блок 12", "Классификатор + блок 12"),
        ],
        row_height=0.79,
        size=18,
    )
    runs = len(protocol["methods"]) * len(protocol["head_learning_rates"]) * len(protocol["seeds"])
    text(
        slide,
        0.72,
        5.10,
        11.9,
        f"{runs} траекторий · 4 варианта × 3 скорости × 3 повтора",
        22,
        bold=True,
    )
    fixed = tune["selected"]["frozen_text"]
    partial = tune["selected"]["partial_text"]
    text(
        slide,
        0.72,
        5.82,
        11.9,
        f"Текстовый старт · фиксация  {num(fixed['rate'], 3)} / {fixed['epoch']} эпох"
        f"   ·   дообучение  {num(partial['rate'], 3)} / {partial['epoch']} эпох",
        19,
    )
    slides.foot(slide, "Скорость обучения головы и эпоха выбраны отдельно для каждого варианта.")
    slides.note(
        slide,
        "0:36",
        "В серии SGD энкодер фиксирован. В серии AdamW сравнивались четыре сочетания "
        "режима энкодера и инициализации. При частичной настройке обновлялись классификатор "
        "и последний блок. Внутри каждого повтора использовались одни разбиения и порядок мини-пакетов.",
    )


def add_tuning(slides, runs, tuning, protocol):
    slide = slides.page("Как подобраны настройки дообучения",
                        "Текстовая инициализация · внутренняя валидация CheXpert")
    epochs = (1, 5, 10)
    methods = (
        ("frozen_text", "Фиксированный энкодер", BLUE),
        ("partial_text", "Частичная настройка", RUST),
    )
    curves = []
    for method, label, color in methods:
        choice = tuning["selected"][method]
        histories = [
            load_run(runs, f"encoder-finetuning/candidates/{method}-lr{choice['rate']:g}-seed{seed}/complete")["history"]
            for seed in protocol["seeds"]
        ]
        values = [mean(next(row["macro_ap"] for row in history if row["epoch"] == epoch)
                       for history in histories) for epoch in epochs]
        curves.append((label, color, choice, values))

    scores = [value for _, _, _, values in curves for value in values]
    first_tick = floor(min(scores) * 100)
    last_tick = max(first_tick + 1, ceil(max(scores) * 100))
    left, right, top, bottom = 1.78, 8.30, 2.44, 5.57

    def plot_x(epoch):
        return left + (right - left) * (epoch - 1) / 9

    def plot_y(score):
        return bottom - (bottom - top) * (100 * score - first_tick) / (last_tick - first_tick)

    slides.text(slide, .72, 1.98, 7.7, "Валидационная macro-AP", 17, color=MUTED)
    tick_step = max(1, ceil((last_tick - first_tick) / 5))
    for tick in range(first_tick, last_tick + 1, tick_step):
        y = plot_y(tick / 100)
        slides.rule(slide, left, y, right, y)
        slides.text(slide, .75, y - .13, .91, num(tick / 100, 2), 14, color=MUTED, center=True)
    slides.rule(slide, left, top, left, bottom, color=MUTED)
    for epoch in epochs:
        x = plot_x(epoch)
        slides.text(slide, x - .22, 5.65, .44, str(epoch), 15, center=True, color=MUTED)
    slides.text(slide, left, 6.02, right - left, "Эпоха", 16, color=MUTED, center=True)

    for y, (label, color, choice, values) in zip((2.43, 4.03), curves, strict=True):
        points = [(plot_x(epoch), plot_y(value)) for epoch, value in zip(epochs, values, strict=True)]
        for start, end in zip(points, points[1:]):
            slides.rule(slide, *start, *end, color=color, width=2)
        for epoch, (x, point_y) in zip(epochs, points, strict=True):
            selected = epoch == choice["epoch"]
            diameter = .19 if selected else .09
            slides.rectangle(slide, x - diameter / 2, point_y - diameter / 2, diameter, diameter,
                             color, kind=slides.shape.DIAMOND if selected else slides.shape.OVAL)
        slides.rectangle(slide, 8.85, y, 3.76, 1.17)
        slides.text(slide, 9.02, y + .12, 3.42, label, 18, color=color, bold=True)
        slides.text(slide, 9.02, y + .49, 3.42,
                    f"Эпоха {choice['epoch']} · скорость {num(choice['rate'], 3)}", 17)
    slides.foot(slide, "Линии — средние по трём повторам. Ромб отмечает выбранную эпоху.")
    slides.note(slide, "0:29",
                "Параметры подбирались отдельно на внутренней валидации. Для фиксированного "
                "энкодера выбраны десятая эпоха и скорость 0,003. Для частичной настройки "
                "выбраны пятая эпоха и скорость 0,001. Скорости относятся к классификатору.")


def add_results(slides, full, steps, tune, uncertainty):
    text = slides.text
    primary = full["primary"]
    improvement = num(primary["delta_macro_ap"], signed=True)
    bounds = interval(primary["interval_95"])
    random_ap, text_ap = map(num, primary_scores(full["results"], primary))
    slide = slides.page(
        "Текстовый старт улучшил результат SGD",
        f"CheXpert · {primary['size']} обучающих пациентов на повтор · пять эпох · три повтора",
    )
    text(slide, 0.72, 2.50, 5.4, f"{random_ap}  →  {text_ap}", 35, bold=True)
    text(slide, 0.72, 3.25, 5.4, "Случайный старт → текстовый старт", 17, color=MUTED)
    slides.rectangle(slide, 6.37, 2.08, 6.24, 2.59)
    text(slide, 6.68, 2.42, 5.55, f"{improvement} macro-AP", 33, color=BLUE, bold=True)
    text(slide, 6.68, 3.40, 5.55, f"Парный 95% ДИ {bounds}", 18)
    text(slide, 0.72, 5.42, 11.9, "Наибольший вклад в средний прирост дал отёк.", 22)
    slides.foot(slide, "Интервал получен парным бутстрепом по пациентам экспертной выборки.")
    slides.note(
        slide,
        "0:37",
        f"При пяти эпохах SGD macro-AP выросла с {random_ap} до {text_ap}. "
        f"Разность составила {improvement}, а нижняя граница парного интервала выше нуля. "
        "Больше всего прибавил отёк. Для кардиомегалии точечная разность отрицательна.",
    )

    slide = slides.page(
        "С дополнительными шагами разность сокращается",
        f"Текстовый минус случайный старт · {primary['size']} пациентов · фиксированный энкодер",
    )
    updates = (8, 40, 160)
    step_rows = [
        steps["contrasts"][f"{primary['size']}_{update}_text_random"]["macro"] for update in updates
    ]
    slides.intervals(
        slide,
        [
            (f"{update} шагов", row["delta"], row["interval_95"], BLUE if i < 2 else RUST)
            for i, (update, row) in enumerate(zip(updates, step_rows, strict=True))
        ],
        (-0.05, 0, 0.05, 0.10, 0.15, 0.20),
        first_y=2.67,
        row_gap=1.07,
    )
    slides.foot(slide, "Для 160 обновлений парный 95% ДИ допускает оба направления разности.")
    slides.note(
        slide,
        "0:33",
        f"После восьми обновлений разность равна {num(step_rows[0]['delta'], signed=True)}, "
        f"после 160 – {num(step_rows[-1]['delta'], signed=True)}. Последний интервал "
        "включает ноль. При оптимизации полного риска до сходимости решения с обоих стартов "
        "практически совпали.",
    )

    contrasts = contrast_rows(uncertainty)
    contrast = "partial_text_minus_frozen_text"
    chexpert = contrasts["expert", contrast]
    chestxdet = contrasts["external", contrast]
    slide = slides.page(
        "Выигрыш при дообучении виден на CheXpert",
        "Частичная настройка минус фиксированный энкодер · текстовый старт в обоих вариантах",
    )
    slides.intervals(
        slide,
        [
            (label, row["estimate"], row["simultaneous_ci_95"], color)
            for label, row, color in (("CheXpert", chexpert, BLUE), ("ChestX-Det", chestxdet, RUST))
        ],
        (-0.02, 0, 0.02, 0.04, 0.06),
        first_y=2.86,
        row_gap=1.28,
    )
    external = {
        key: tune["methods"][key]["external"]["macro_auroc"]
        for key in ("frozen_text", "partial_text")
    }
    auroc = f"{num(external['frozen_text'])} → {num(external['partial_text'])}"
    text(slide, 0.72, 5.53, 11.9, f"Macro-AUROC на ChestX-Det · {auroc}", 20)
    text(slide, 0.72, 5.98, 11.9, "Скорость обучения и эпоха подобраны отдельно для каждого варианта.", 17)
    slides.foot(
        slide, f"Одновременные 95% ДИ для {uncertainty['family_size']} контрастов на двух наборах."
    )
    slides.note(
        slide,
        "0:39",
        f"На CheXpert прирост при текстовом старте равен {num(chexpert['estimate'], signed=True)}. "
        f"На ChestX-Det он равен {num(chestxdet['estimate'], signed=True)}, но интервал включает ноль. "
        "На внешнем наборе точечная macro-AUROC снизилась. Интервалы одновременные для восьми "
        "контрастов, параметры каждого варианта подбирались отдельно.",
    )

    return improvement, chexpert, chestxdet


def add_chestxdet_example(slides, cases):
    slide = slides.page("Пример ошибки на ChestX-Det", "Один признак · два снимка · один вариант модели")
    for x, (image, heading) in zip((.72, 4.74, 8.76), chestxdet_panels(cases), strict=True):
        slides.text(slide, x, 1.87, 3.85, heading, 17, bold=True, center=True)
        slides.picture(slide, image, x, 2.22, 3.85, 2.40)
    slides.text(slide, 4.08, 3.16, .43, "→", 23, color=BLUE, center=True)
    for x, case, label, color in zip((.72, 6.79), cases, ("С меткой выпота", "Без метки выпота"),
                                     (BLUE, RUST), strict=True):
        slides.rectangle(slide, x, 4.73, 5.82, .68)
        slides.text(slide, x + .19, 4.86, 4.19, label, 20, bold=True)
        slides.text(slide, x + 4.35, 4.81, 1.25, num(case["logit"], 3), 26,
                    bold=True, color=color, center=True)
    left, right, y = 2.74, 10.56, 5.66
    slides.rule(slide, left, y, right, y, color=MUTED)
    for tick in (0, .1, .2, .3, .4, .5, .6):
        x = left + (right - left) * tick / .6
        slides.rule(slide, x, y, x, y + .07, color=MUTED)
        slides.text(slide, x - .18, y + .08, .36, num(tick, 1), 13, center=True, color=MUTED)
    for case, color, marker in zip(cases, (BLUE, RUST),
                                   (slides.shape.OVAL, slides.shape.DIAMOND), strict=True):
        x = left + (right - left) * case["logit"] / .6
        slides.rectangle(slide, x - .075, y - .075, .15, .15, color, kind=marker)
    slides.text(slide, .72, 5.55, 1.88, "Шкала логита", 16, color=MUTED)
    low, high = (num(case["logit"], 3) for case in cases)
    slides.text(slide, .72, 6.08, 11.9, f"{high} > {low}: модель поставила снимок без метки выпота выше.",
                22, bold=True)
    slides.text(slide, .72, 6.53, 11.9, "Маска и контуры взяты из разметки. Логит рассчитан для всего снимка.",
                16, color=MUTED)
    slides.note(slide, "0:32",
                "Слева показана маска выпота из разметки ChestX-Det, в центре два контура крупнее. "
                "У снимка справа такой метки нет, "
                "но модель ставит этот снимок выше: 0,467 больше 0,409. "
                "Это ошибка ранжирования относительно разметки. Оценки взяты из повтора 17 "
                "частичной настройки с текстовой инициализацией.")


def add_limitations(slides):
    slide = slides.page("Ограничения исследования")
    for y, title, body in (
        (1.67, "Данные", "Один энкодер. Пять признаков на CheXpert, четыре на ChestX-Det."),
        (2.97, "Оценка", "Оценочные наборы использовались повторно. Связь снимков ChestX-Det\n"
                          "с пациентами неизвестна."),
        (4.53, "Применимость", "Калибровку и качество при клинических порогах не оценивали."),
    ):
        slides.rule(slide, .72, y, 12.61, y)
        slides.text(slide, .72, y + .22, 2.47, title, 22, color=BLUE, bold=True)
        slides.text(slide, 3.27, y + .22, 9.34, body, 21)
    slides.foot(slide, "Дальнейшая проверка требует независимой выборки с группировкой по пациентам.")
    slides.note(slide, "0:26",
                "Исследование ограничено одним энкодером и выбранными признаками. "
                "Оценочные наборы использовались повторно, а снимки ChestX-Det нельзя "
                "сгруппировать по пациентам. Для переноса результатов нужна независимая выборка.")


def add_closing(slides, improvement, chexpert, chestxdet, uncertainty):
    interactions = contrast_rows(uncertainty)
    expert_interaction = interactions["expert", "interaction"]
    external_interaction = interactions["external", "interaction"]
    slide = slides.page("Выводы")
    conclusions = [
        (
            improvement,
            "Гипотеза 1. Текстовый старт улучшил macro-AP\nв основном сравнении SGD.",
            BLUE,
        ),
        (
            num(expert_interaction["estimate"], signed=True),
            "Гипотеза 2. Взаимодействие на CheXpert\n"
            "Разность эффектов при двух стартах.",
            BLUE,
        ),
        (
            num(external_interaction["estimate"], signed=True),
            "Взаимодействие на ChestX-Det\nОдновременный 95% ДИ включает ноль.",
            RUST,
        ),
    ]
    slides.text(slide, 0.72, 1.53, 11.89, "Разности macro-AP после подбора настроек", 16, color=MUTED)
    for y, (value, detail, color) in zip((2.05, 3.53, 5.01), conclusions, strict=True):
        slides.rule(slide, 0.72, y, 12.61, y)
        slides.text(slide, 0.72, y + 0.29, 2.69, value, 31, bold=True, color=color)
        slides.text(slide, 3.46, y + 0.28, 9.15, detail, 21)
    slides.note(
        slide,
        "0:38",
        "Первое сравнение поддерживает гипотезу о пользе текстовой инициализации при пяти "
        "эпохах SGD. Для второй гипотезы сравнивались эффекты дообучения при двух стартах: "
        "на CheXpert интервал выше нуля, на ChestX-Det включает ноль. Эта серия имеет "
        "исследовательский характер, результат нужно проверить на независимой выборке.",
    )


def add_reserve(slides, tune, uncertainty, robustness, peer, budget_runs):
    slide = slides.page(
        "Резерв · четыре варианта адаптации",
        "Отдельный подбор настроек для каждого варианта · средние по трём повторам",
    )
    names = (
        "Фиксированный · случайный старт",
        "Фиксированный · текстовый старт",
        "Частичная настройка · случайный старт",
        "Частичная настройка · текстовый старт",
    )
    slides.table(
        slide,
        1.98,
        (4.55, 1.82, 1.84, 1.83, 1.85),
        (
            "Энкодер и старт",
            "CheXpert\nAP",
            "CheXpert\nAUROC",
            "ChestX-Det\nAP",
            "ChestX-Det\nAUROC",
        ),
        [
            (
                name,
                *(
                    num(tune["methods"][method][dataset][key])
                    for dataset in ("expert", "external")
                    for key in ("macro_ap", "macro_auroc")
                ),
            )
            for name, method in zip(names, METHODS, strict=True)
        ],
        row_height=0.66,
        size=16,
    )
    contrasts = contrast_rows(uncertainty)
    for y, dataset, label in (
        (5.59, "expert", "CheXpert"),
        (6.02, "external", "ChestX-Det"),
    ):
        row = contrasts[dataset, "interaction"]
        slides.text(
            slide,
            0.72,
            y,
            11.9,
            f"Взаимодействие · {label}  {num(row['estimate'], signed=True)} macro-AP"
            f"  {interval(row['simultaneous_ci_95'])}",
            17,
        )
    slides.foot(
        slide, "Одновременные 95% ДИ. Взаимодействие = Δ при текстовом старте − Δ при случайном."
    )
    slides.note(
        slide,
        "Резерв",
        "Для каждого старта я вычел macro-AP фиксированного варианта из macro-AP частично "
        "настроенного. Затем сравнил эти две разности. На CheXpert интервал взаимодействия "
        "выше нуля, а на ChestX-Det включает ноль. Сравнение относится к процедурам после подбора.",
    )

    cohorts = robustness["results"]["5"]["contrasts"]
    count = len(cohorts["random"]["by_cohort"])
    slide = slides.page(
        f"Резерв · устойчивость на {count} обучающих группах",
        "Фиксированный энкодер · 500 пациентов на группу · пять эпох SGD",
    )
    slides.table(
        slide,
        2.15,
        (4.1, 1.85, 3.7, 2.24),
        ("Сравнение", "Δ macro-AP", "95% ДИ по двум источникам", "Δ > 0 в группах"),
        [
            (
                label,
                num(cohorts[method]["delta_macro_ap"], signed=True),
                interval(cohorts[method]["joint_ci_95"]),
                f"{cohorts[method]['positive_cohorts']} / {count}",
            )
            for label, method in (
                ("Текстовый − случайный", "random"),
                ("Текстовый − нулевой", "zero"),
            )
        ],
        row_height=0.85,
    )
    slides.text(
        slide,
        0.72,
        5.35,
        11.9,
        "Перевыборка охватывает экспертных пациентов и обучающие группы.",
        20,
    )
    slides.foot(slide, "Все модели оценены на той же экспертной выборке CheXpert.")
    slides.note(
        slide,
        "Резерв",
        "При вопросе об устойчивости пояснить, что изменялся состав "
        "обучения. Для сравнения с нулевым стартом совместный интервал включает ноль.",
    )

    peer_rows = {
        row["regime"]: row
        for row in peer["cells"]
        if row["budget"] == 100 and row["reference"] == "lp_text"
    }
    labels = {"shared_validation": "Отдельная валидация · AP", "total_budget": "Общий лимит · BCE"}
    slide = slides.page(
        "Резерв · что входит в бюджет разметки", "CheXpert · текстовый SGD минус LP+text-Bin"
    )
    slides.table(
        slide,
        2.08,
        (3.58, 3.04, 1.65, 3.62),
        ("Режим и критерий", "Обучение + настройка", "Δ macro-AP", "Одновременный 95% ДИ"),
        [
            (
                labels[regime],
                f"{record['support_patients_per_fit']} + {person_count(record['tune_patients_per_fit'])}",
                num(peer_rows[regime]["delta"], signed=True),
                interval(peer_rows[regime]["simultaneous_ci_95"]),
            )
            for regime, record in budget_runs.items()
        ],
        row_height=0.85,
    )
    slides.text(
        slide, 0.72, 5.31, 11.9, "Между режимами меняются и состав выборок, и критерий подбора.", 20
    )
    slides.foot(slide, "LP+text-Bin – бинарная адаптация опубликованного метода.")
    slides.note(
        slide,
        "Резерв",
        "Показать при вопросе об экономии разметки. В полном бюджете "
        "обучение и подбор делят один лимит. Интервал допускает оба направления разности.",
    )


def build_deck(runs, template):
    slides = Slides(template)
    full = load_run(runs, "full/metrics")
    tuning = load_run(runs, "encoder-finetuning/metrics")
    uncertainty = load_run(runs, "encoder-finetuning/uncertainty")
    protocol = load_run(runs, "encoder-finetuning/protocol")
    expert_cases, cases, _ = load_examples(runs)
    add_opening(slides, full["primary"], load_run(runs, "encoder-finetuning/manifest"))
    first, second = expert_cases
    add_chexpert_example(
        slides, first, title="Первый снимок CheXpert: плевральный выпот", panel="а",
        takeaway="Для каждого признака модель выдаёт отдельный логит.", duration="0:29",
        notes="На первом снимке эксперт отметил плевральный выпот. Слева показана область "
              "обрезки, в центре вход модели до нормализации. Справа пять отдельных логитов "
              "и экспертная разметка. Для перевода логита в решение нужен порог.",
    )
    add_chexpert_example(
        slides, second, title="Второй снимок CheXpert: кардиомегалия и отёк", panel="б",
        takeaway="На втором снимке эксперт отметил два признака.", duration="0:16",
        notes="На втором снимке отмечены кардиомегалия и отёк. Модель выдаёт все пять логитов, "
              "а экспертная отметка может быть положительной сразу для нескольких признаков.",
    )
    add_experiment_design(slides, tuning, protocol)
    add_tuning(slides, runs, tuning, protocol)
    results = add_results(
        slides,
        full,
        load_run(runs, "fixed-steps/metrics"),
        tuning,
        uncertainty,
    )
    add_chestxdet_example(slides, cases)
    add_limitations(slides)
    add_closing(slides, *results, uncertainty)
    title = slides.deck.slides[0]
    final_title = slides.copy_design(title, title.shapes)
    slides.note(final_title, "0:06", "Спасибо за внимание. Готов ответить на вопросы.")
    add_reserve(
        slides,
        tuning,
        uncertainty,
        load_run(runs, "robustness/metrics"),
        load_run(runs, "peer-comparison/uncertainty"),
        {
            regime: load_run(runs, f"peer-comparison/{regime}-100")
            for regime in ("shared_validation", "total_budget")
        },
    )
    return slides.deck


def main():
    parser = argparse.ArgumentParser(description="Собрать презентацию для защиты в PPTX и PDF.")
    parser.parse_args()
    if shutil.which("libreoffice") is None:
        parser.exit(1, "Для экспорта презентации требуется команда libreoffice.\n")
    root = project_root()
    report = root / "reports" / "coursework"
    template = report / "presentation-template.pptx"
    if not template.is_file():
        parser.exit(1, f"Не найден шаблон оформления: {template}\n")
    try:
        deck = build_deck(root / "runs", template)
    except ModuleNotFoundError as error:
        if error.name != "pptx":
            raise
        parser.exit(
            1, 'Установите зависимости презентации: python -m pip install -e ".[presentation]"\n'
        )
    except FileNotFoundError as error:
        parser.exit(1, f"Не найден сохранённый результат: {error.filename}\n")

    output = report / "build"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="slides-", dir=output) as temporary:
        work = Path(temporary)
        pptx = work / "coursework-presentation.pptx"
        pdf = pptx.with_suffix(".pdf")
        deck.save(str(pptx))
        process = subprocess.run(
            [
                "libreoffice",
                f"-env:UserInstallation={(work / 'lo-profile').as_uri()}",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(work),
                str(pptx),
            ],
            capture_output=True,
            text=True,
        )
        if process.returncode or not pdf.is_file():
            parser.exit(1, f"Не удалось экспортировать PDF.\n{process.stdout}{process.stderr}")
        for path in (pptx, pdf):
            path.replace(output / path.name)
            print(output / path.name)


if __name__ == "__main__":
    main()
