# Chess Cheat Detector

**Автор:** Лепин Артём Андреевич

## Постановка задачи

Цель проекта — построить бинарный детектор читерства в шахматах на уровне
отдельного хода. Для каждого хода модель получает эмбеддинг размерности 1024 и
должна предсказать, был ли ход сделан человеком самостоятельно (`y=0`) или с
использованием компьютерной подсказки (`y=1`).

Обучение проводится на синтетическом датасете, а финальная оценка качества — на
независимом реальном турнирном датасете. Такой сценарий позволяет проверить не
только качество на train/test split, но и переносимость модели на более сложные
и шумные реальные данные.

## Формат входных и выходных данных

- **Вход:** эмбеддинг шахматного хода в виде массива `.npy` / JSON.
  Размерность одного эмбеддинга — 1024.
- **Выход:**
  - `probability` — вероятность принадлежности хода к читерскому классу;
  - `label` — бинарная метка после применения порога.

## Метрики

Основная метрика проекта — **F1-score** для читерского класса (`y=1`).
Дополнительно репортятся:

- **Precision** — чтобы контролировать число ложных обвинений;
- **Recall** — чтобы понимать, какую долю читерских ходов модель находит;
- **Accuracy** — как вспомогательная общая метрика.

## Валидация и тест

- **Train / validation / test** формируются на synthetic датасете.
- Разбиение выполняется **по игрокам**, чтобы избежать утечки между сплитами.
- **Финальная оценка** проводится на real tournament датасете, который не
  используется при обучении.

## Датасеты

![Datasets description](datasets_description.png)

1. **Dataset A (Synthetic Lichess).** Датасет для обучения и offline-оценки.
   Для каждой позиции формируется пара объектов: ход человека (`y=0`) и ход
   шахматной программы (`y=1`).
2. **Dataset B (Real tournament).** Независимая тестовая выборка из реальных
   турнирных партий, где для каждого хода известно, использовалась ли
   компьютерная подсказка.

## Моделирование

### Бейзлайн

В качестве простых ориентиров рассматриваются:

1. **All-Cheat** — всегда предсказывать `y=1`;
2. **Random (prior-matched)** — случайный прогноз с вероятностью класса `1`,
   равной доле читерских ходов.

### Основная модель

В текущей версии проекта используется **линейный бинарный классификатор**
(`LogregModule`) поверх замороженных эмбеддингов. Обучение реализовано через
**PyTorch Lightning**.

Используемые гиперпараметры по умолчанию согласованы между конфигами:

- `learning_rate = 3e-4`
- `weight_decay = 0.0`
- `batch_size = 1024`
- `epochs = 10`
- `validation_fraction = 0.1`
- `threshold_grid = 0.05 ... 0.90`

## Технологии

В проекте используются следующие технологии:

- `uv` — управление окружением и зависимостями;
- `pre-commit` — базовые проверки качества кода;
- `PyTorch Lightning` — обучение модели;
- `DVC` — версионирование датасетов;
- `Hydra` — конфигурирование пайплайна;
- `MLflow` — логирование экспериментов и serving;
- `ONNX` + `onnxruntime` — экспорт и проверка inference-графа.

## Структура репозитория

```text
chess-cheat-detector/
├── .dvc/                           # служебные файлы DVC
├── configs/                        # Hydra-конфиги
│   ├── data/default.yaml           # пути к synthetic и tournament данным
│   ├── model/logreg.yaml           # гиперпараметры модели
│   ├── train/default.yaml          # параметры обучения и артефактов
│   ├── infer/default.yaml          # параметры инференса
│   ├── export/default.yaml         # параметры ONNX-экспорта
│   ├── mlflow/default.yaml         # настройки MLflow tracking
│   ├── train.yaml                  # входная конфигурация train
│   ├── infer.yaml                  # входная конфигурация infer
│   ├── export.yaml                 # входная конфигурация export_onnx
│   └── package_mlflow.yaml         # упаковка модели для MLflow Serving
|
├── chess_cheat_detector/           # основной Python-пакет
│   ├── commands.py                 # unified CLI для train / infer / export
│   ├── config_utils.py             # работа с Hydra-конфигами и путями
│   ├── data.py                     # загрузка данных, split, Dataset, DataModule
│   ├── evaluation.py               # метрики, threshold search, вероятности
│   ├── export_onnx.py              # экспорт checkpoint -> ONNX
│   ├── infer.py                    # локальный инференс из checkpoint
│   ├── mlflow_pyfunc_model.py      # pyfunc-модель для MLflow Serving
│   ├── mlflow_utils.py             # логирование параметров и артефактов
│   ├── model.py                    # Lightning-модель
│   ├── package_mlflow.py           # упаковка ONNX-модели в MLflow format
│   ├── plot_utils.py               # построение графиков обучения
│   └── train.py                    # основной training pipeline
|
├── data/raw/                       # данные, управляемые через DVC
├── transfer_synth_to_tournament.ipynb  # исходный исследовательский ноутбук
├── pyproject.toml                  # зависимости проекта
├── uv.lock                         # lock-файл uv
├── .pre-commit-config.yaml         # настройки pre-commit
├── .flake8                         # настройки flake8
└── README.md                       # документация проекта
```

## Setup

1. Клонируем репозиторий и переходим в папку проекта:

```bash
git clone https://github.com/artem-lepin-ml/chess-cheat-detector.git
cd chess-cheat-detector
```

2. Устанавливаем `uv`:

```bash
python3 -m pip install --user uv
```

3. Создаём виртуальное окружение и ставим зависимости:

```bash
~/.local/bin/uv sync
```

4. Активируем окружение:

```bash
source .venv/bin/activate
```

5. Устанавливаем git-хуки:

```bash
pre-commit install
```

6. При необходимости проверяем форматирование и линтеры:

```bash
pre-commit run -a
```

## Data Management

Данные версионируются с помощью `DVC`.

Трекинг датасетов выполняется через:

```text
data/raw/synth.dvc
data/raw/tourn.dvc
```

Если DVC remote уже настроен, данные можно подтянуть так:

```bash
dvc pull
```

Если файлы были добавлены локально вручную, их можно заново проиндексировать:

```bash
dvc add data/raw/synth data/raw/tourn
```

## Train

Запуск обучения по умолчанию:

```bash
python -m chess_cheat_detector.train
```

Пример переопределения конфигов через Hydra:

```bash
python -m chess_cheat_detector.train train.epochs=1 train.batch_size=512
```

Что делает train pipeline:

1. Загружает synthetic датасет и строит split по игрокам.
2. Обучает линейный классификатор на эмбеддингах.
3. Подбирает threshold по validation F1.
4. Считает метрики на synthetic test.
5. Оценивает перенос на tournament датасете.
6. Сохраняет артефакты, графики и MLflow-лог.

После обучения появляются:

```text
artifacts/best_model.ckpt
artifacts/threshold.json
artifacts/metrics.json
plots/loss_curve.png
plots/threshold_search.png
plots/confusion_matrix.png
mlruns/
```

Запуск локального UI для экспериментов:

```bash
mlflow ui --backend-store-uri mlruns
```

## Production Preparation

### Экспорт в ONNX

Экспорт checkpoint в ONNX:

```bash
python -m chess_cheat_detector.export_onnx
```

Пример override пути к выходному файлу через unified CLI:

```bash
python -m chess_cheat_detector.commands export_onnx
```

После экспорта выполняется `onnxruntime` smoke-check: ONNX-модель сравнивается с
PyTorch-моделью на случайном батче.

### Упаковка для MLflow Serving

После ONNX-экспорта модель можно упаковать в MLflow pyfunc формат:

```bash
python -m chess_cheat_detector.commands package_mlflow
```

Результат сохраняется в:

```text
artifacts/mlflow_model
```

## Infer

Локальный инференс из checkpoint:

```bash
python -m chess_cheat_detector.infer infer.input_path=path/to/embeddings.npy
```

Можно переопределить пути к артефактам:

```bash
python -m chess_cheat_detector.infer \
  infer.input_path=path/to/embeddings.npy \
  infer.checkpoint_path=artifacts/best_model.ckpt \
  infer.threshold_path=artifacts/threshold.json
```

Поддерживаемые форматы входа:

- `.npy` с массивом формы `(1024,)` или `(N, 1024)`;
- `.json` со списком эмбеддингов;
- `.json` с объектом вида `{"inputs": [[...], [...]]}`.

Результат сохраняется в `artifacts/predictions.json`.

## Inference Server

После упаковки pyfunc-модели можно поднять локальный MLflow Serving server:

```bash
mlflow models serve -m artifacts/mlflow_model -p 5000 --no-conda
```

MLflow-модель поддерживает два явных формата входа:

1. `dataframe_records` c полем `embedding`
2. `dataframe_records` c полем `inputs`

Примеры:

```bash
curl -X POST http://127.0.0.1:5000/invocations \
  -H "Content-Type: application/json" \
  -d '{"dataframe_records": [{"embedding": [0.0, 0.0, 0.0]}]}'
```

```bash
curl -X POST http://127.0.0.1:5000/invocations \
  -H "Content-Type: application/json" \
  -d '{"dataframe_records": [{"inputs": [0.0, 0.0, 0.0]}]}'
```

Для реального запроса поле `embedding` или `inputs` должно содержать вектор из 1024 чисел. Ответ сервера содержит поля `probability` и `label`.

Чтобы ответ был осмысленным нужно, чтобы вектор хода должен быть получен с помощью модели ALLIE с параметром elo_self=2500. Репозиторий модели: https://github.com/ippolito-cmu/allie.