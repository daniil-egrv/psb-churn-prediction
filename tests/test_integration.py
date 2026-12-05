# -*- coding: utf-8 -*-
"""
Интеграционный тест полного сценария работы через функции интерфейса:
загрузка данных → обучение → сохранение модели → загрузка модели →
прогноз по одному клиенту и по CSV → сравнение моделей.
"""

import pandas as pd

from src import interface as ui
from src import preprocessing as prep


def no_progress(*args, **kwargs):
    """Заглушка индикатора выполнения Gradio (в тестах он не нужен)."""


def test_full_scenario(tmp_path, monkeypatch, clients_csv):
    """Полный сценарий пользователя проходит без ошибок."""
    # Файлы приложения пишем во временную папку, а не в outputs/ проекта
    monkeypatch.setattr(ui, "OUTPUT_DIR", tmp_path / "outputs")
    state = ui.AppState()

    # 1. Загрузка данных из локальной копии и сохранение очищенного набора
    state, summary, preview = ui.on_load_local(state)
    assert "Набор загружен" in summary and len(preview) == ui.PREVIEW_ROWS
    saved_path, _ = ui.on_save_dataset("Очищенный набор", "clean.csv", state)
    assert pd.read_csv(saved_path).shape == (10127, 20)
    text, quality, *plots = ui.on_analyze(state)
    assert "дубликатов" in text and len(quality) == 20

    # 2. Обучение градиентного бустинга и сохранение модели в файл
    state, log, figure, metrics = ui.on_train(ui.MODEL_GB, 50, 0.1, False, state, progress=no_progress)
    assert "Время обучения" in log and figure is not None
    assert float(metrics.loc[metrics["Метрика"] == "Доля верных ответов", "Проверочная выборка"].iloc[0]) >= 0.7
    model_path, _ = ui.on_save_model("gb_test", state)
    assert model_path.endswith(".joblib")

    # 3. Загрузка сохранённой модели из файла и важность признаков
    state, description = ui.on_load_model_file(model_path, state)
    assert "градиентный бустинг" in description
    importance, _ = ui.on_importance(state, progress=no_progress)
    assert len(importance) == len(prep.MODEL_FEATURES)

    # 4. Прогноз для одного клиента из формы
    values = [ui.DEFAULT_CLIENT[col] for col in prep.MODEL_FEATURES]
    probabilities, verdict = ui.on_predict_one(state, *values)
    assert abs(sum(probabilities.values()) - 1) < 1e-6 and "Вероятность ухода" in verdict

    # 5. Прогноз по CSV-файлу и сохранение результата
    table, result_path, batch_summary, segments = ui.on_predict_csv(str(clients_csv), state)
    assert segments["Клиентов"].sum() == 15
    result = pd.read_csv(result_path)
    assert len(result) == 15 and set(result["Решение"]) <= {"уйдёт", "останется"}
    assert "Обработано клиентов: **15**" in batch_summary

    # 6. Сравнение моделей репозитория и текущей модели
    comparison, plot, csv_path, compare_summary, roc, lift, lift_plot = ui.on_compare(
        list(ui.BUILTIN_MODELS), None, True, state)
    assert lift["Клиентов"].sum() == len(state.prepared["y_test"])
    assert len(comparison) == 5  # базовая линия + 3 модели + текущая
    assert (comparison["Доля верных ответов"] >= 0.7).iloc[1:].all()
    assert "Лучшая модель" in compare_summary


def test_interface_builds():
    """Интерфейс собирается без ошибок и содержит все вкладки."""
    demo = ui.build_interface()
    config = demo.get_config_file()
    labels = {c.get("props", {}).get("label") for c in config["components"]}
    for tab in ("Данные", "Обучение", "Модель", "Прогноз", "Сравнение"):
        assert tab in labels
