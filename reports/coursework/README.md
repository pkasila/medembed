# Исходники курсовой

- `main.tex` – точка входа курсовой со списком литературы и всеми приложениями.
- `preamble.tex` — общие пакеты, макросы и оформление.
- `chapters/`, `appendices/`, `frontmatter.tex`, `conclusion.tex`, `references.tex` — содержимое документов.
- Численные фрагменты и рисунки генерируются из результатов в `runs/`.

Соберите PDF после завершения требуемых экспериментов:

```bash
medembed report build
```

Готовая курсовая появится в `reports/coursework/build/main.pdf`. Сборка проверяет лимит в 60 страниц от титульного листа до конца заключения. Список литературы и приложения входят в общий объём PDF. Затем проверьте утверждения и ссылки:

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

Для экспорта PDF нужны LibreOffice и Times New Roman или метрически совместимый Liberation Serif. [Шаблон](presentation-template.pptx) хранит титул и рамку слайда из исходной презентации. [Модуль генерации](../../src/medembed/reports/presentation.py) собирает 16 слайдов доклада на 7–8 минут и 3 слайда для вопросов. В `reports/coursework/build/` появляются `coursework-presentation.pptx` с заметками докладчика и `coursework-presentation.pdf` для просмотра и показа.

Для сборки нужны сохранённые результаты из `runs/full/`, `runs/fixed-steps/`, `runs/encoder-finetuning/`, `runs/robustness/` и `runs/peer-comparison/`. Для наглядных примеров используются снимки по путям из манифеста дообучения, сохранённые логиты повтора 17 и контуры выпота из разметки ChestX-Det. И в курсовой, и в презентации показаны два снимка CheXpert. Контрольные точки моделей для сборки не требуются.
