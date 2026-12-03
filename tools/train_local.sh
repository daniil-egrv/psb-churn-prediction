#!/usr/bin/env bash
# Переобучение итоговых моделей на компьютере автора.
# Выполняет research.ipynb целиком (модели model1.pt, model2.pt, model3.joblib,
# таблицы и графики пересоздаются) и проверяет воспроизводимость.
# Скрипт не меняет настройки git и ничего не коммитит: изменённые файлы
# автор проверяет и фиксирует сам. Запуск из корня репозитория:
#   bash tools/train_local.sh
set -eu
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
if [ ! -x venv_check/bin/python ]; then
  $PY -m venv venv_check
  venv_check/bin/pip install -q -r requirements.txt
fi
echo "1. Выполнение research.ipynb (несколько минут)…"
s=$(date +%s)
venv_check/bin/jupyter nbconvert --to notebook --execute --inplace research.ipynb
echo "   время: $(( $(date +%s) - s )) с"
echo "2. Проверка воспроизводимости"
venv_check/bin/python -m src.pipeline | tail -2
echo "3. Итоговые метрики:"
cat results/comparison.csv
echo
echo "Готово. Изменённые файлы: git status"
