#!/usr/bin/env bash
# Инсталляционная проверка (macOS или Linux).
# Создаёт чистое виртуальное окружение, ставит зависимости, запускает автотесты,
# проверку воспроизводимости, тетрадь research.ipynb и приложение.
# Журнал пишется в results/install_check_local.txt (другой файл — переменная LOG,
# другой заголовок — переменная TITLE). Если хотя бы один шаг не прошёл,
# скрипт завершается с кодом 1 и перечисляет неудачные шаги в конце журнала.
# Запуск из корня репозитория: bash tools/check_install.sh
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=${LOG:-results/install_check_local.txt}
TITLE=${TITLE:-Инсталляционная проверка на компьютере автора}
# Журнал и список ошибок пишутся во временные файлы вне папки results/: на шаге 5
# эта папка восстанавливается из резервной копии и затёрла бы их
TMP_LOG=$(mktemp)
FAILS=$(mktemp)
PY=${PYTHON:-python3}

# Записывает шаг в список неудачных, если код завершения не 0
check() {
  if [ "$1" -ne 0 ]; then echo "$2" >> "$FAILS"; fi
}

{
  echo "$TITLE"
  echo "Дата: $(date '+%Y-%m-%d %H:%M %Z')"
  echo "ОС: $(uname -srm)"
  if command -v sysctl >/dev/null 2>&1 && sysctl -n machdep.cpu.brand_string >/dev/null 2>&1; then
    echo "Процессор: $(sysctl -n machdep.cpu.brand_string), ядер: $(sysctl -n hw.ncpu)"
    echo "ОЗУ: $(( $(sysctl -n hw.memsize) / 1073741824 )) ГБ"
    command -v sw_vers >/dev/null 2>&1 && echo "macOS: $(sw_vers -productVersion)"
  else
    echo "Процессор:$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2), ядер: $(nproc)"
  fi
  echo "Python: $($PY --version)"
  echo
  echo "1. Новое виртуальное окружение venv_check"
  rm -rf venv_check && $PY -m venv venv_check
  check $? "1. создание окружения"
  echo "2. pip install -r requirements.txt"
  s=$(date +%s); venv_check/bin/pip install -q -r requirements.txt > /tmp/pip_check.log 2>&1
  code=$?; check $code "2. установка зависимостей"
  echo "   код завершения: $code, время: $(( $(date +%s) - s )) с"
  echo "3. Автотесты pytest"
  venv_check/bin/python -m pytest -q > /tmp/pytest_check.log 2>&1
  code=$?; check $code "3. автотесты"
  echo "   код завершения: $code; $(tail -1 /tmp/pytest_check.log)"
  echo "4. Воспроизводимость метрик моделей из репозитория"
  venv_check/bin/python -m src.pipeline > /tmp/pipeline_check.log 2>&1
  code=$?; check $code "4. воспроизводимость метрик"
  tail -17 /tmp/pipeline_check.log | sed 's/^/   /'
  echo "   код завершения: $code"
  echo "5. Выполнение research.ipynb целиком (копия research_check.ipynb)"
  # Копия моделей, таблиц и разбиения: после проверки всё возвращается как было
  BACKUP=$(mktemp -d)
  cp -R model1.pt model2.pt model3.joblib preprocessor.joblib results data/split_indices.json "$BACKUP"/
  s=$(date +%s); venv_check/bin/jupyter nbconvert --to notebook --execute research.ipynb \
      --output research_check.ipynb > /tmp/nb_check.log 2>&1
  code=$?; check $code "5. выполнение тетради"
  echo "   код завершения: $code, время: $(( $(date +%s) - s )) с"
  if [ -f research_check.ipynb ]; then
    venv_check/bin/python - <<'PYEOF' | sed 's/^/   /'
import json
nb = json.load(open("research_check.ipynb", encoding="utf-8"))
for cell in nb["cells"]:
    for out in cell.get("outputs", []):
        text = "".join(out.get("text", []))
        for line in text.splitlines():
            if line.startswith(("Источник данных", "Время обучения", "Процессор", "PyTorch", "Градиентный бустинг обучен", "Все метрики")):
                print(line)
PYEOF
    echo "   Метрики на тесте после обучения на этом компьютере:"
    sed 's/^/   /' results/comparison.csv
  fi
  # Возвращаем модели, таблицы и разбиение из резервной копии
  cp "$BACKUP"/model1.pt "$BACKUP"/model2.pt "$BACKUP"/model3.joblib "$BACKUP"/preprocessor.joblib .
  cp "$BACKUP"/split_indices.json data/
  rm -rf results && cp -R "$BACKUP"/results results && rm -rf "$BACKUP"
  rm -f research_check.ipynb
  echo "6. Запуск приложения python main.py"
  venv_check/bin/python main.py > /tmp/main_check.log 2>&1 &
  APP=$!; sleep 25
  http=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:7860/)
  echo "   ответ http://127.0.0.1:7860: HTTP $http"
  [ "$http" = "200" ]; check $? "6. запуск приложения"
  kill $APP 2>/dev/null
  echo
  if [ -s "$FAILS" ]; then
    echo "ИТОГ: есть ошибки на шагах:"
    sed 's/^/   /' "$FAILS"
  else
    echo "ИТОГ: все шаги пройдены."
  fi
} 2>&1 | tee "$TMP_LOG"
mv "$TMP_LOG" "$LOG"
echo "Журнал сохранён: $LOG"
if [ -s "$FAILS" ]; then rm -f "$FAILS"; exit 1; fi
rm -f "$FAILS"
