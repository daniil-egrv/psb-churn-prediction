#!/usr/bin/env bash
# Переобучение итоговых моделей на компьютере автора.
# Выполняет research.ipynb целиком (модели model1.pt, model2.pt, model3.joblib,
# таблицы и графики пересоздаются), проверяет воспроизводимость и затем
# запускает инсталляционную проверку (журнал results/install_check_local.txt).
# Скрипт не меняет настройки git и ничего не коммитит: изменённые файлы
# автор проверяет и фиксирует сам. При любой ошибке, в том числе при
# расхождении метрик, скрипт останавливается с ненулевым кодом.
# Запуск из корня репозитория:
#   bash tools/train_local.sh
set -euo pipefail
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
echo "4. Инсталляционная проверка в чистом окружении (несколько минут)…"
bash tools/check_install.sh
echo
echo "Готово. Изменённые файлы: git status"
