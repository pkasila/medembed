# Исходники курсовой

- `main.tex` и `supplement.tex` — точки входа основного текста и электронного приложения.
- `preamble.tex` — общие пакеты, макросы и оформление.
- `chapters/`, `appendices/`, `frontmatter.tex`, `conclusion.tex`, `references.tex` — содержимое документов.
- Численные фрагменты и рисунки генерируются из результатов в `runs/`.

Соберите оба PDF после завершения требуемых экспериментов:

```bash
medembed report build
```

Готовые документы появятся в `reports/coursework/build/main.pdf` и `reports/coursework/build/supplement.pdf`. Затем проверьте утверждения и ссылки:

```bash
medembed report audit
```

Сборка использует XeLaTeX и `pdfinfo`. Для аудита также нужен Pandoc. Сценарий сборки не запускает обучающие эксперименты.

## Презентация для защиты

Из корня репозитория выполните:

```bash
python -m pip install -e ".[presentation]"
medembed report presentation
```

Для экспорта PDF нужны LibreOffice и Times New Roman или метрически совместимый Liberation Serif. [Шаблон](presentation-template.pptx) хранит титул и рамку слайда из исходной презентации. [Модуль генерации](../../src/medembed/reports/presentation.py) собирает 10 слайдов доклада на 7–8 минут и 3 слайда для вопросов. В `reports/coursework/build/` появляются `coursework-presentation.pptx` с заметками докладчика и `coursework-presentation.pdf` для просмотра и показа.

Для сборки нужны сохранённые JSON из `runs/full/`, `runs/fixed-steps/`, `runs/encoder-finetuning/`, `runs/robustness/` и `runs/peer-comparison/`. Слайды содержат агрегированные результаты. Исходные снимки, индивидуальные оценки и контрольные точки моделей для этой команды не требуются.
