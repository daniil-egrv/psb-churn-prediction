# -*- coding: utf-8 -*-
"""
Тесты исправлений по четвёртой проверке кода (БР-23 … БР-27 в tests/bug_reports.md)
и автотесты тест-кейсов ТК-10, ТК-11.
"""

import pytest

from src import data
from src import interface as ui
from src import preprocessing as prep
from src import visualization as viz


def no_progress(*args, **kwargs):
    """Заглушка индикатора выполнения Gradio."""


# --- БР-26: счётные признаки должны быть целыми --------------------------------


@pytest.mark.parametrize("column, value", [
    ("Dependent_count", 1.5), ("Total_Trans_Ct", 10.7), ("Customer_Age", 45.5),
    ("Months_Inactive_12_mon", "2,5"), ("Contacts_Count_12_mon", 0.1), ("Total_Relationship_Count", 3.2),
])
def test_fractional_counts_rejected(clean_df, column, value):
    """Дробное значение в счётном поле отклоняется с сообщением на русском."""
    client = clean_df[prep.MODEL_FEATURES].head(1).astype(object)
    client[column] = value
    with pytest.raises(data.DataLoadError, match="должно быть целое число"):
        prep.validate_client_data(client)


@pytest.mark.parametrize("column, value", [
    ("Customer_Age", 45.0), ("Total_Trans_Ct", "42"), ("Credit_Limit", 4549.5),
    ("Total_Amt_Chng_Q4_Q1", "0,75"), ("Avg_Utilization_Ratio", 0.25),
])
def test_whole_and_fractional_amounts_accepted(clean_df, column, value):
    """Целые значения в счётных полях и дробные суммы и доли допустимы."""
    client = clean_df[prep.MODEL_FEATURES].head(1).astype(object)
    client[column] = value
    assert len(prep.validate_client_data(client)) == 1


def test_fractional_age_in_form():
    """Возраст 45,5 в форме прогноза: прогноз не выполняется."""
    state = ui.AppState()
    ui.on_load_builtin("model2.pt — улучшенная нейросеть", state)
    client = dict(ui.DEFAULT_CLIENT, Customer_Age=45.5)
    probabilities, text = ui.on_predict_one(state, *[client[c] for c in prep.MODEL_FEATURES])
    assert probabilities is None and "целое число" in text


# --- БР-27: подписи графиков ------------------------------------------------------


def test_gradient_boosting_loss_axis():
    """У бустинга ось X графика потерь подписана числом деревьев, а не эпохами."""
    state = ui.AppState()
    ui.on_load_local(state)
    _, _, figure, _ = ui.on_train(ui.MODEL_GB, 20, 0.1, False, state, progress=no_progress)
    assert figure.axes[0].get_xlabel() == "Итерация (число деревьев)"


def test_confusion_matrix_title_not_overlapped():
    """Заголовок матрицы ошибок выводится над рисунком и не пересекается со шкалой цвета."""
    figure = viz.plot_confusion_matrix([[1652, 49], [66, 259]], "Матрица ошибок улучшенной нейросети")
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    title = figure._suptitle.get_window_extent(renderer)
    colorbar = figure.axes[1].get_window_extent(renderer)
    assert not title.overlaps(colorbar)


# --- ТК-10, ТК-11: обучение улучшенной нейросети и сохранение в файл ----------


def test_train_improved_mlp_in_app():
    """ТК-10: улучшенная нейросеть обучается в приложении: журнал по эпохам, порог, метрики на проверке."""
    state = ui.AppState()
    ui.on_load_local(state)
    state, log, figure, metrics = ui.on_train(ui.MODEL_MLP, 30, 0.001, True, state, progress=no_progress)
    assert "Эпоха" in log and "Подобран порог решения" in log and "Время обучения" in log
    assert figure is not None and len(metrics) == 5
    assert state.model.info["architecture"]["batch_norm"] is True


def test_save_and_reload_mlp_from_app(tmp_path, monkeypatch):
    """ТК-11: модель, обученная в приложении, сохраняется в my_model.pt и загружается обратно."""
    monkeypatch.setattr(ui, "OUTPUT_DIR", tmp_path)
    state = ui.AppState()
    ui.on_load_local(state)
    ui.on_train(ui.MODEL_MLP, 3, 0.001, False, state, progress=no_progress)
    description_before = state.model.describe()
    path, _ = ui.on_save_model("my_model", state)
    assert path.endswith("my_model.pt")
    reloaded = ui.AppState()
    _, description_after = ui.on_load_model_file(path, reloaded)
    assert description_after == description_before
