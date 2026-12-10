# Воспроизведение экспериментов

Все команды запускаются из корня репозитория. Для базового конвейера и синтетического примера установите проект командой `python -m pip install -e .`; для разработки используйте `python -m pip install -e ".[dev]"`. Пути `data/` и `runs/` остаются относительно корня проекта.

## Подготовка среды и данных

`pyproject.toml` задаёт диапазоны базовых зависимостей, а `requirements-lock.txt` фиксирует полное окружение воспроизведения, включая библиотеки для обработки изображений. Для него сначала установите сборку PyTorch под вашу машину, затем lock-файл. Пример для CPU:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-lock.txt
```

Получите [CheXpert](https://aimi.stanford.edu/datasets/chexpert-chest-x-rays) и распакуйте его в `data/CheXpert-v1.0-small`. Для внешней оценки VinDr-CXR нужен официальный набор с [PhysioNet](https://physionet.org/content/vindr-cxr/1.0.0/). Не изменяйте исходные файлы наборов между связанными запусками.

## Основной конвейер

```bash
medembed demo --output runs/synthetic
medembed run --root data/CheXpert-v1.0-small --output runs/pilot --profile pilot --device cpu
medembed run --root data/CheXpert-v1.0-small --output runs/full --profile full --device cpu
medembed summary --output runs/full
```

Для CUDA замените `--device cpu` на `--device cuda`. Пилот содержит основное сравнение, полный профиль добавляет большие обучающие бюджеты. Общие кэши можно задать через `--cache`.

## Дополнительные анализы

Команды продолжают использовать результаты в `runs/`; повторный запуск с тем же каталогом вывода продолжает сохранённые этапы или пересчитывает отчёт из прогнозов, когда это поддерживает сценарий.

```bash
medembed followup chexpert --output runs/fixed-steps
medembed followup robustness --root data/CheXpert-v1.0-small --full runs/full --cache runs/cache --output runs/robustness --device cpu
medembed followup zero-grid --root data/CheXpert-v1.0-small --full runs/full --robustness runs/robustness --output runs/zero-grid
medembed cohorts confirm --root data/CheXpert-v1.0-small --output runs/zero-grid-new-cohorts
```

Текстовый старт и анализ гипотез доступны через `medembed text-prior` и `medembed hypotheses`. Сравнение peer-методов выполняется командами `medembed peers fetch`, `compare`, `extend`, `uncertainty` и `report`. Факторный анализ и проверка сопоставленных меток сгруппированы под `medembed selection`. Внешняя оценка запускается как `medembed external chestxdet`; VinDr-команды доступны через `medembed followup vindr` и `medembed text-prior vindr`.

Частичная тонкая настройка использует команды `medembed finetune prepare|cache|train|analyze|run`. Для длительного запуска используйте `medembed finetune worker`. Подробные параметры каждой команды можно посмотреть через `medembed COMMAND --help`.

## Проверки и результаты

Модульные проверки находятся в `tests/` и запускаются так:

```bash
python -m unittest discover -s tests -v
```

Сценарии сохраняют протоколы, метрики, прогнозы и кэшированные представления в каталоге, переданном через `--output`. В публичных материалах используйте агрегированные показатели, не индивидуальные прогнозы.
