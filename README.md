# Head-JLens Tracing

*Tracing the Transfer and Recovery of Intermediate Concepts Across Attention Heads with the Jacobian Lens*

Исследуем, как модель передаёт и восстанавливает промежуточную сущность в задачах вида «имя → шкафчик → цвет». План первого эксперимента — интерполировать выход ранней головы между двумя именами, измерить изменение head-level J-score шкафчика в поздних головах и проверить их роль через activation patching. На этапе каркаса доступна команда `preflight`.

## Структура

| Путь | Назначение |
|---|---|
| `src/head_jlens_tracing/{datasets,jlens,experiments}/` | Python-код генерации сцен, работы с линзами и экспериментальных вмешательств |
| `scripts/{datasets,jlens,experiments,runpod}/` | Скрипты запуска, включая настройку GPU pod |
| `notebooks/{datasets,jlens,experiments}/` | Jupyter notebooks для проверки сцен, исследования readouts и разбора экспериментов |
| `configs/{datasets,jlens,experiments}/` | Конфигурации. Первый шаблон — `experiments/boxes/pilot.json` |
| `tests/{datasets,jlens,experiments}/` | Тесты соответствующих частей проекта |
| `data/{raw,processed}/` | Исходные и подготовленные данные |
| `results/` | Локальные результаты и логи. Для каждого запуска используйте отдельный подкаталог |

## RunPod

В GPU pod с Python 3.11 и драйвером, совместимым с CUDA 12.8, откройте терминал в корне репозитория и выполните:

```bash
bash scripts/runpod/setup.sh
```

Скрипт создаёт `.venv`, устанавливает PyTorch из индекса cu128, проект в editable-режиме и зависимости для тестов. Затем проверяет зависимости и выполняет небольшое матричное умножение на GPU. Для следующей терминальной сессии:

```bash
source .venv/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m head_jlens_tracing.cli preflight --config configs/experiments/boxes/pilot.json --device cuda
python -m pytest -q
```

Чтобы сохранить отчёт об окружении, перенаправьте stdout команды `preflight` в JSON-файл внутри каталога запуска. На RunPod размещайте репозиторий и результаты на томе с нужным сроком хранения.

## Локальная проверка

В Linux используйте `python3.11 -m venv .venv` и `source .venv/bin/activate`. В Windows PowerShell используйте `py -3.11 -m venv .venv` и `.\.venv\Scripts\Activate.ps1`. После активации:

```bash
python -m pip install -e ".[dev]"
python -m head_jlens_tracing.cli preflight --config configs/experiments/boxes/pilot.json --device cpu
python -m pytest -q
```

Для notebooks дополнительно установите `python -m pip install -e ".[notebooks]"` и выберите ядро из того же окружения. В pilot-конфиге заданы seed и сетка интерполяции для будущего эксперимента. Текущий preflight читает идентификатор эксперимента и проверяет выбранное окружение.
