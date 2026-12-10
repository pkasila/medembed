# MedEmbed

Исследовательский проект по текстовой инициализации классификатора и частичной тонкой настройке BiomedCLIP для анализа рентгенограмм.

## Быстрый старт

Требуются Linux, Python 3.13 и зависимости из `pyproject.toml`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
medembed demo --output runs/synthetic
```

Для разработки установите `python -m pip install -e ".[dev]"`. Для работы с изображениями и полного закреплённого набора зависимостей следуйте [руководству по воспроизведению](docs/reproduction.md).

## Данные и запуск

Получите CheXpert у [Stanford AIMI](https://aimi.stanford.edu/datasets/chexpert-chest-x-rays) и распакуйте в `data/CheXpert-v1.0-small`. Затем запустите основной эксперимент:

```bash
medembed run --root data/CheXpert-v1.0-small --output runs/full --profile full --device cpu
medembed summary --output runs/full
```

Подробные команды для дополнительных экспериментов и подготовки VinDr-CXR находятся в [руководстве по воспроизведению](docs/reproduction.md).

## Комплект для защиты

Исходники курсовой и шаблон слайдов находятся в [`reports/coursework/`](reports/coursework/). Из корня репозитория запустите команды на сохранённых результатах экспериментов:

```bash
medembed report build
medembed report audit
medembed report presentation
```

В `reports/coursework/build/` находятся четыре итоговых файла.

- `main.pdf` — курсовая.
- `supplement.pdf` — электронное приложение.
- `coursework-presentation.pptx` — редактируемые слайды и заметки докладчика.
- `coursework-presentation.pdf` — версия для показа.

Системные зависимости и требуемые артефакты перечислены в [руководстве по сборке](reports/coursework/README.md).

## Структура

- `src/medembed/core.py` — основной конвейер и совместимый интерфейс; `src/medembed/_core/` — модули чтения данных, модели, метрик и файлового ввода-вывода.
- `src/medembed/experiments/` — дополнительные протоколы и анализы.
- `src/medembed/datasets/` — загрузчики и обработка наборов данных.
- `src/medembed/finetuning/` — частичная тонкая настройка энкодера.
- `src/medembed/reports/` — генерация рисунков и таблиц; `reports/audit/` содержит общие функции аудита, а `audit_coursework.py` запускает проверки.
- `tests/` — модульные и регрессионные проверки.

Каталоги `data/` и `runs/` содержат локальные данные и результаты экспериментов и не входят в Git. Не публикуйте индивидуальные прогнозы; для распространения используйте агрегированные результаты.
