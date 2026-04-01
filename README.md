# Chess Cheat Detector

**Автор:** Лепин Артём Андреевич

## Постановка задачи

Разработка детектора читерства в шахматах. Задача формулируется как бинарная классификация на уровне отдельного хода: необходимо определить, был ли сыгранный ход сделан человеком самостоятельно (y=0) или с использованием подсказок шахматного движка (y=1). Цель — обучить модель на синтетических данных (Dataset A) и измерить качество ее обобщении на независимом датасете из реальных турниров (Dataset B).

## Формат входных и выходных данных

- **Вход:** Эмбеддинг шахматного хода в виде `.npy`/`.npz` массива полученный с помощью ALLIE -- трансформера, обученного на шахматных ходах как токенах. Размерность эмбеддинга -- 1024.
- **Выход:** Вероятность принадлежности хода к читерскому классу (float от 0 до 1) и бинарная метка (0 или 1) после применения порога.

## Метрики

Целевая метрика -- **F1-Score** для класса читерского класса (y=1). Также репортим **Precision** и **Recall** для читерского класса. Эти метрики важны для баланса между контролем ложных обвинений (Precision) и долей найденных нарушителей (Recall).

## Валидация и тест

- **Обучение и валидация** проводятся на синтетическом датасете с разбиением на train / val / test.
- **Финальное тестирование** проводится на независимом реальном турнирном датасете для оценки обобщающей способности детектора.

## Датасеты

![Datasets description](datasets_description.png)

1. **Dataset A (Synthetic Lichess):** Датасет для обучения. Для каждой из 450k позиций из онлайн-партий построено 2 элемента выборки (X, y): (X=<ход игрока из партии>, y=0) и (X=<ход читерской программы>, y=1). Выборка сбалансирована и содержит 900k ходов. В качестве читерских программ использовались две самые популярные шахматные программы (Stockfish, Leela) с разными параметрами силы игры.
2. **Dataset B (Real tournament):** Тестовая выборка. Содержит 38,5k ходов из 500 партий. Собран на основе игр людей с использованием плагина для читерства, который для каждого хода помечал, использовал ли игрок компьютерную подсказку на этом ходе (y=1) или нет (y=0). Выборка несбалансированная: доля читерских ходов (y=1) составляет 25%.

## Моделирование

### Бейзлайн

В качестве базовых решений используются:

1. **All-Cheat:** Модель всегда предсказывает класс 1 (читер).
2. **Random (prior-matched):** Случайное предсказание класса 1 с вероятностью, равной доле читерских ходов в датасете.

### Основная модель

MLP (двуслойная нейросеть на PyTorch), обучаемая поверх замороженных эмбеддингов с оптимизатором Adam. Код обучения реализован с использованием фреймворка PyTorch Lightning.

## Внедрение

Обученная модель будет конвертирована в формат ONNX для ускорения. Инференс обернут в REST API сервис с помощью MLflow Serving, принимающий на вход эмбеддинг хода и возвращающий вероятность использования подсказки.

## Setup

Клонируем репозиторий и переходим в него:

```bash
git clone https://github.com/artem-lepin-ml/chess-cheat-detector.git
cd chess-cheat-detector
```

Устанавливаем `uv`:

```bash
python3 -m pip install --user uv
```

Создаём окружение и ставим зависимости:

```bash
~/.local/bin/uv sync
```

Активируем окружение:

```bash
source .venv/bin/activate
```

## Data

Проект использует два датасета, которые версионируются через DVC:

- `data/raw/synth` - synthetic датасет для обучения и offline-оценки;
- `data/raw/tourn` - реальный tournament датасет для финальной оценки переноса.

Трекинг датасетов выполняется через DVC-файлы:

```text
data/raw/synth.dvc
data/raw/tourn.dvc
```

Если remote уже настроен, данные подтягиваются одной командой:

```bash
.venv/bin/dvc pull
```

Если данные добавляются локально вручную, их состояние можно переиндексировать так:

```bash
.venv/bin/dvc add data/raw/synth data/raw/tourn
```

## Train

Основной запуск обучения теперь идёт через Hydra-конфиг:

```bash
python -m chess_cheat_detector.train
```

Пример override без редактирования кода:

```bash
python -m chess_cheat_detector.train train.epochs=5 train.batch_size=512
```

Этот запуск обучает модель на synthetic датасете, подбирает порог на validation, считает метрики на synthetic test и затем оценивает перенос на tournament датасете. После обучения сохраняются артефакты в папку `artifacts/`, графики в `plots/`, а параметры и метрики логируются в локальный MLflow tracking store `mlruns/`.

Посмотреть эксперименты можно так:

```bash
mlflow ui --backend-store-uri mlruns
```

## Production Preparation

Экспорт модели в ONNX (предполагается, что чекпоинт `artifacts/best_model.ckpt` уже получен после обучения):

```bash
python -m chess_cheat_detector.export_onnx
```

Пример override пути к выходному файлу:

```bash
python -m chess_cheat_detector.export_onnx export.onnx_path=artifacts/custom_model.onnx
```

Экспорт также можно вызвать через unified CLI:

```bash
python -m chess_cheat_detector.commands export_onnx
```

После экспорта выполняется smoke-check через `onnxruntime`: проверяется, что ONNX-модель даёт те же logits на случайном батче, что и исходная PyTorch-модель.

Упаковка ONNX-модели и `threshold.json` в MLflow pyfunc формат:

```bash
python -m chess_cheat_detector.package_mlflow
```

Альтернатива через unified CLI:

```bash
python -m chess_cheat_detector.commands package_mlflow
```

После этого локальный inference server можно поднять так:

```bash
mlflow models serve -m artifacts/mlflow_model -p 5000 --no-conda
```

Пример запроса:

```bash
curl -X POST http://127.0.0.1:5000/invocations \
  -H "Content-Type: application/json" \
  -d '{"dataframe_records": [{"embedding": [0.0, 0.0, 0.0]}]}'
```

Для реального запроса список `embedding` должен содержать 1024 числа. Ответ сервера возвращает `probability` и `label`.

## Infer

После обучения будут сохранены артефакты:

```text
artifacts/best_model.ckpt
artifacts/threshold.json
artifacts/metrics.json
```

Запуск предсказания на новых эмбеддингах:

```bash
python -m chess_cheat_detector.infer infer.input_path=path/to/embeddings.npy
```

Можно переопределить пути к артефактам так:

```bash
python -m chess_cheat_detector.infer \
  infer.input_path=path/to/embeddings.npy \
  infer.checkpoint_path=artifacts/best_model.ckpt \
  infer.threshold_path=artifacts/threshold.json
```

Поддерживаются входные форматы:

- `.npy` с массивом формы `(1024,)` или `(N, 1024)`;
- `.json` со списком эмбеддингов или объектом вида `{"inputs": [[...], [...]]}`.

Результат сохраняется в `artifacts/predictions.json`.
