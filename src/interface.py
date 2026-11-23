# -*- coding: utf-8 -*-
"""
Веб-интерфейс сервиса прогнозирования оттока держателей кредитных карт (Gradio).

Весь текст интерфейса — на русском языке. Приложение состоит из вкладок:
«Данные», «Обучение», «Модель», «Прогноз», «Сравнение», «О сервисе».
"""

from pathlib import Path

import gradio as gr

from src.data import PROJECT_ROOT
from src.models import AUTHOR, THESIS_TOPIC

# Папка, куда приложение сохраняет файлы пользователя (наборы, модели, прогнозы)
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Заголовок приложения
APP_TITLE = "Сервис прогнозирования оттока держателей кредитных карт"

# Скрипт для заголовка страницы: принудительно включаем русский язык встроенных
# подписей Gradio (кнопки загрузки файлов, «Очистить» и т.п.) независимо от
# языка браузера пользователя
FORCE_RUSSIAN_HEAD = """
<script>
  Object.defineProperty(navigator, "language", {get: () => "ru-RU"});
  Object.defineProperty(navigator, "languages", {get: () => ["ru-RU", "ru"]});
</script>
"""


class AppState:
    """
    Состояние сеанса пользователя: загруженный набор, подготовленные выборки,
    текущая модель. Для каждого пользователя Gradio создаёт свою копию.
    """

    def __init__(self):
        self.raw_df = None          # исходная таблица в том виде, как загружена
        self.clean_df = None        # очищенный набор (после prepare_dataset)
        self.source = ""            # описание источника данных
        self.prepared = None        # выборки после preprocessing.prepare_data
        self.model = None           # текущая модель (models.LoadedModel)
        self.last_history = None    # история последнего обучения

    def require_data(self):
        """Проверяет, что набор данных загружен, иначе выводит ошибку на русском."""
        if self.prepared is None:
            raise gr.Error("Сначала загрузите набор данных на вкладке «Данные».")

    def require_model(self):
        """Проверяет, что модель обучена или загружена."""
        if self.model is None:
            raise gr.Error("Сначала обучите модель на вкладке «Обучение» или загрузите её на вкладке «Модель».")


def output_path(file_name: str) -> Path:
    """Возвращает путь для сохранения файла в папке outputs/ (папка создаётся)."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Убираем из имени символы, недопустимые в именах файлов
    safe = "".join(ch for ch in file_name if ch not in '\\/:*?"<>|').strip() or "file"
    return OUTPUT_DIR / safe


def build_interface() -> gr.Blocks:
    """Собирает интерфейс приложения из вкладок."""
    with gr.Blocks(title=APP_TITLE) as demo:
        state = gr.State(AppState)
        gr.Markdown(f"# {APP_TITLE}\n"
                    "Прототип для процесса удержания держателей кредитных карт "
                    "розничного бизнеса ПАО «Банк ПСБ». Данные — открытый учебный набор BankChurners.")
        with gr.Tabs():
            pass
        gr.Markdown(f"---\nАвтор: {AUTHOR}. Тема ВКР: «{THESIS_TOPIC}».")
    return demo


def launch(**kwargs):
    """Запускает веб-приложение (по умолчанию на http://127.0.0.1:7860)."""
    demo = build_interface()
    demo.launch(head=FORCE_RUSSIAN_HEAD, **kwargs)
