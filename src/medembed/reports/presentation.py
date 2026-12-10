"""Build the editable defence slides and their PDF from saved experiment results."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from ..paths import project_root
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

    def page(self, title, subtitle=None):
        if self.frame_used:
            slide = self.deck.slides.add_slide(self.frame.slide_layout)
            slide.background.fill.solid()
            slide.background.fill.fore_color.rgb = self.rgb(WHITE)
            for shape in self.frame_shapes:
                if shape.shape_type != self.picture_type:
                    slide.shapes._spTree.insert_element_before(deepcopy(shape._element), "p:extLst")
            # Add the crest as a picture so that the new slide owns its image relationship.
            for shape in self.frame_shapes:
                if shape.shape_type == self.picture_type:
                    slide.shapes.add_picture(
                        BytesIO(shape.image.blob), shape.left, shape.top, shape.width, shape.height
                    )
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

    def note(self, slide, duration, content):
        slide.notes_slide.notes_text_frame.text = f"{duration}\n{content}"

    def table(self, slide, y, widths, headers, rows, *, row_height=0.71, size=17):
        data = [headers, *rows]
        table = slide.shapes.add_table(
            len(data),
            len(headers),
            self.inches(0.72),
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
        "0:25",
        "В этой работе я исследовал адаптацию BiomedCLIP для анализа фронтальных "
        "рентгенограмм. В первой серии обучался только классификатор, во второй я дополнительно "
        "дообучал последний блок визуального энкодера. Покажу, где эти способы дали выигрыш "
        "и как меняется вывод при переносе на другой набор снимков.",
    )

    slide = slides.page("Цель и задачи исследования")
    text(slide, 0.72, 1.55, 11.9, "Цель", 22, color=BLUE, bold=True)
    text(
        slide,
        0.72,
        2.02,
        11.9,
        "Оценить влияние текстовой инициализации и частичной настройки BiomedCLIP\n"
        "на ранжирование рентгенограмм при неполной разметке и малой выборке.",
        23,
    )
    slides.rule(slide, 0.72, 3.24, 12.61, 3.24)
    text(slide, 0.72, 3.49, 11.9, "Задачи", 22, color=BLUE, bold=True)
    text(
        slide,
        0.72,
        4.02,
        11.9,
        "1. Подготовить разбиения по пациентам и обработать неизвестные метки.\n"
        "2. Сравнить начальные веса при фиксированном энкодере.\n"
        "3. Сопоставить четыре варианта адаптации с AdamW.\n"
        "4. Оценить перенос результата и стоимость подбора.",
        22,
    )
    slides.note(
        slide,
        "0:42",
        "Моя цель — оценить, как инициализация и частичная настройка BiomedCLIP влияют "
        "на ранжирование снимков при неполной разметке и ограниченном объёме обучения. "
        "Изучив способы адаптации мультимодальных моделей, я подготовил разбиения, "
        "сравнил начальные веса для классификатора и проверил четыре варианта обучения "
        "в отдельной серии. Затем я оценил неопределённость результатов, перенос на другой "
        "набор данных, объём разметки для подбора и вычислительные затраты.",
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
            f"При {primary['size']} пациентах и пяти эпохах SGD текстовый старт даёт более высокую\n"
            "macro-AP, чем случайный, при фиксированном энкодере.",
        ),
        (
            4.72,
            "Гипотеза 2",
            "В серии с AdamW эффект дообучения последнего блока на macro-AP\n"
            "зависит от инициализации классификатора.",
        ),
    )
    for y, label, explanation in entries:
        text(slide, 0.72, y, 2.12, label, 21, color=BLUE, bold=True)
        text(slide, 3.0, y, 9.6, explanation, 20)
    slides.foot(slide, "Macro-AP — среднее значений average precision по признакам.")
    slides.note(
        slide,
        "0:41",
        "Я исследовал два способа адаптации одной мультимодальной модели при неполной разметке. "
        "Первая гипотеза относится к фиксированному энкодеру. Я сравнил текстовые и случайные "
        "начальные веса при равных нормах. Вторая гипотеза исследовательская. Я проверил, "
        "меняется ли эффект дообучения последнего блока при смене инициализации. Основной "
        "показатель — macro-AP. Я вычислял average precision для каждого признака "
        "и усреднял эти значения с одинаковым весом.",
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
        ("Подбор настроек", validation, "пациента общей\nвнутренней валидации"),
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
        f"Серия AdamW · {selection_pool} пациентов на обучение и подбор",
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
    slides.foot(slide, "CheXpert — Irvin и соавт. (2019). ChestX-Det — Liu, Lian и Yu (2020).")
    slides.note(
        slide,
        "0:52",
        "Я разделил CheXpert по пациентам на обучение, подбор настроек и итоговую оценку. "
        f"В основном сравнении я использовал три повтора по {primary['size']} пациентов. "
        f"В серии AdamW в трёх повторах {person_count(training_pool)} уникальных пациентов "
        f"пошли на обучение, ещё {validation} — на подбор. Общий пул — {selection_pool} пациентов. "
        f"Экспертная выборка содержит {images} снимка от {experts} пациентов. "
        "В CheXpert оценивались ателектаз, кардиомегалия, консолидация, отёк и плевральный выпот. "
        f"На ChestX-Det я оценил четыре общих признака на {external} снимках. Настройки для "
        "этой оценки я выбрал на внутренней валидации CheXpert.",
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
        "0:47",
        "Я получал из каждого снимка вектор из 512 компонент. Для каждого признака "
        "я подавал текстовому энкодеру два описания, с признаком и без него. Разностью "
        "нормированных текстовых векторов я инициализировал веса классификатора. На этапе "
        "оценки классификатор получает представление снимка и выдаёт балл для каждого "
        "признака. Я учитывал в функции потерь только известные метки. Маска сохраняет "
        "различие между отрицательной и неизвестной меткой.",
    )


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
        "0:47",
        "В первой серии я обучал только классификатор с SGD. Во второй серии я использовал "
        f"AdamW и {protocol['train_patients_per_seed']} пациентов на повтор. "
        "Я сопоставил два способа инициализации в каждом режиме энкодера. При частичной "
        "настройке я обучал классификатор и двенадцатый блок. Разбиения, порядок мини-батчей "
        "и сетка поиска были одинаковыми. По внутренней валидации для текстовых вариантов "
        f"я выбрал {fixed['epoch']} эпох и скорость "
        f"{num(fixed['rate'], 3)} у фиксированного энкодера, {partial['epoch']} эпох "
        f"и {num(partial['rate'], 3)} у частично обучаемого. Разность поэтому относится "
        "к двум отдельно настроенным процедурам.",
    )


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
        "0:44",
        f"При {primary['size']} обучающих пациентах и пяти эпохах SGD я получил разность "
        f"{improvement}. При переходе от случайного старта к текстовому macro-AP выросла "
        f"с {random_ap} до {text_ap}. При парном бутстрепе я использовал одни и те же перевыборки "
        "для обеих моделей. Нижняя граница интервала положительна. В среднем больше всего "
        "прибавил отёк, а для кардиомегалии точечная разность отрицательна. Поэтому общий "
        "прирост не следует переносить на каждый признак.",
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
        "0:45",
        "Здесь я использовал те же обучающие выборки и менял число обновлений. "
        "На графике показана разность между текстовым и случайным стартами. После восьми "
        f"обновлений она составляет {num(step_rows[0]['delta'], signed=True)}, после 160 — "
        f"{num(step_rows[-1]['delta'], signed=True)}, причём последний интервал пересекает "
        "ноль. На 24 дополнительных обучающих группах я проверил устойчивость результата "
        "на той же экспертной выборке. Контрольный решатель полного риска дал практически одинаковые "
        "решения с обоих стартов. Эти результаты согласуются с тем, что польза текстового "
        "старта проявляется прежде всего при ограниченном числе обновлений.",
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
    text(slide, 0.72, 5.79, 11.9, f"Macro-AUROC на ChestX-Det · {auroc}", 20)
    slides.foot(
        slide, f"Одновременные 95% ДИ для {uncertainty['family_size']} контрастов на двух наборах."
    )
    slides.note(
        slide,
        "0:55",
        f"На CheXpert я получил прирост macro-AP при текстовом старте "
        f"{num(chexpert['estimate'], signed=True)}. Для ChestX-Det точечная разность равна "
        f"{num(chestxdet['estimate'], signed=True)}, и интервал {interval(chestxdet['simultaneous_ci_95'])} "
        "допускает и ухудшение, и улучшение. Я рассчитал одновременные интервалы "
        "для четырёх контрастов на каждом наборе. На внешнем наборе точечная "
        "macro-AUROC снизилась. Состав признаков, частоты и правила разметки различаются "
        "между наборами. Выводы основаны на разностях внутри каждого набора.",
    )

    return improvement, chexpert, chestxdet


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
            "Гипотеза 2. На CheXpert эффект дообучения был выше\n"
            "при текстовом старте, чем при случайном.",
            BLUE,
        ),
        (
            num(external_interaction["estimate"], signed=True),
            "На ChestX-Det интервал разности этих эффектов\nвключает ноль.",
            RUST,
        ),
    ]
    slides.text(slide, 0.72, 1.53, 11.89, "Разности macro-AP", 16, color=MUTED)
    for y, (value, detail, color) in zip((2.05, 3.53, 5.01), conclusions, strict=True):
        slides.rule(slide, 0.72, y, 12.61, y)
        slides.text(slide, 0.72, y + 0.29, 2.69, value, 31, bold=True, color=color)
        slides.text(slide, 3.46, y + 0.28, 9.15, detail, 21)
    slides.note(
        slide,
        "0:49",
        "В первом сравнении я получил преимущество текстовых весов при пяти эпохах SGD. "
        "По второй гипотезе я получил положительную разность эффектов на CheXpert. "
        "На ChestX-Det интервал этой разности включает ноль. Если сравнивать только "
        f"варианты с текстовым стартом, выигрыш при дообучении составил "
        f"{num(chexpert['estimate'], signed=True)} на CheXpert и "
        f"{num(chestxdet['estimate'], signed=True)} на ChestX-Det. Для внешнего результата "
        "интервал тоже включает ноль. Я использовал прежнюю экспертную выборку CheXpert "
        "и бутстреп по снимкам ChestX-Det. Следующий шаг — оценка на новых данных "
        "с группировкой снимков по пациентам.",
    )


def add_reserve(slides, tune, uncertainty, robustness, peer, budget_runs):
    slide = slides.page(
        "Резерв · четыре варианта адаптации",
        "Метрики усреднены по трём повторам. Интервалы строились для разностей macro-AP.",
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
    labels = {"shared_validation": "Общая валидация · AP", "total_budget": "Полный лимит · BCE"}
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
    slides.foot(slide, "LP+text-Bin — бинарная адаптация опубликованного метода.")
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
    add_opening(slides, full["primary"], load_run(runs, "encoder-finetuning/manifest"))
    add_experiment_design(slides, tuning, load_run(runs, "encoder-finetuning/protocol"))
    results = add_results(
        slides,
        full,
        load_run(runs, "fixed-steps/metrics"),
        tuning,
        uncertainty,
    )
    add_closing(slides, *results, uncertainty)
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
