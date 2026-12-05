# -*- coding: utf-8 -*-
"""
Тесты исправлений по второй проверке кода (БР-14 … БР-22 в tests/bug_reports.md).
"""

import numpy as np
import pytest
import torch

from src import data
from src import evaluation as ev
from src import interface as ui
from src import pipeline
from src import preprocessing as prep
from src import training
from src import visualization as viz


def no_progress(*args, **kwargs):
    """Заглушка индикатора выполнения Gradio."""


def subset(prepared, n_train):
    """Копия выборок с первыми n_train строками обучающей части."""
    small = dict(prepared)
    small["X_train"], small["y_train"] = prepared["X_train"][:n_train], prepared["y_train"][:n_train]
    return small


# --- БР-14: воспроизводимость обучения на одном компьютере -----------------


def test_training_is_deterministic(prepared):
    """Два обучения с одним random_state дают одинаковые веса; вычисления в одном потоке."""
    params = dict(epochs=3, hidden_sizes=(16, 8), batch_norm=True, dropout=0.3, log=lambda *a: None)
    first, _, _ = training.train_mlp(subset(prepared, 1000), **params)
    second, _, _ = training.train_mlp(subset(prepared, 1000), **params)
    for a, b in zip(first.state_dict().values(), second.state_dict().values()):
        assert torch.equal(a, b)
    assert torch.get_num_threads() == 1
    assert torch.are_deterministic_algorithms_enabled()


# --- БР-17: последний пакет из одного клиента -------------------------------


@pytest.mark.parametrize("n_train", [65, 129, 40])
def test_last_batch_of_one_does_not_break_batchnorm(prepared, n_train):
    """Обучающая выборка 64·k + 1 строк не роняет BatchNorm; выборка меньше пакета обучается одним пакетом."""
    net, history, _ = training.train_mlp(subset(prepared, n_train), epochs=2, hidden_sizes=(8, 4),
                                         batch_norm=True, log=lambda *a: None)
    assert len(history["train_loss"]) == 2 and np.isfinite(history["train_loss"]).all()


def test_dataloader_drop_last():
    """drop_last=True отбрасывает неполный последний пакет."""
    x, y = np.zeros((65, 3)), np.zeros(65)
    assert len(prep.make_dataloader(x, y, batch_size=64, drop_last=True)) == 1
    assert len(prep.make_dataloader(x, y, batch_size=64)) == 2


# --- БР-18: код возврата проверки воспроизводимости ---------------------------


@pytest.mark.parametrize("ok, code", [(True, 0), (False, 1)])
def test_pipeline_exit_code(monkeypatch, ok, code):
    """python -m src.pipeline завершается с кодом 1 при расхождении метрик."""
    import pandas as pd
    monkeypatch.setattr(pipeline, "check_reproducibility", lambda: (pd.DataFrame({"a": [1]}), ok))
    assert pipeline.main() == code


# --- БР-16, БР-22: сравнение текущей модели и критерии «лучшей» модели ------


def test_compare_current_model_trained_on_own_data(tmp_path, monkeypatch, raw_df):
    """Модель, обученная на своём наборе, оценивается на тесте своего набора и с предупреждением."""
    monkeypatch.setattr(ui, "OUTPUT_DIR", tmp_path / "outputs")
    state = ui.AppState()
    path = tmp_path / "first_2000.csv"
    raw_df.head(2000).to_csv(path, index=False)
    ui.on_upload_csv(str(path), state)
    ui.on_train(ui.MODEL_GB, 30, 0.1, False, state, progress=no_progress)
    table, _, _, summary, _, lift, _ = ui.on_compare(["model3.joblib — градиентный бустинг"], None, True, state)
    own = table[table["Модель"].str.contains("тест своего набора")]
    assert len(own) == 1 and "400 кл." in own["Модель"].iloc[0]
    assert "Внимание" in summary and "first_2000.csv" in summary
    assert lift["Клиентов"].sum() == len(prep.load_split_indices()["test"])
    assert state.model.info["extra"]["standard_dataset"] is False


def test_compare_names_both_criteria(tmp_path, monkeypatch):
    """В сводке явно названы критерии: F1 для лучшей модели и ROC-AUC для охвата."""
    monkeypatch.setattr(ui, "OUTPUT_DIR", tmp_path / "outputs")
    *_, summary, _, _, _ = ui.on_compare(list(ui.BUILTIN_MODELS), None, False, ui.AppState())
    assert "по главной метрике F1" in summary and "наибольшим ROC-AUC" in summary


def test_saved_model_from_own_data_gets_warning(tmp_path, monkeypatch, raw_df):
    """Файл модели, обученной на своём наборе, при сравнении получает предупреждение."""
    monkeypatch.setattr(ui, "OUTPUT_DIR", tmp_path / "outputs")
    state = ui.AppState()
    path = tmp_path / "first_2000.csv"
    raw_df.head(2000).to_csv(path, index=False)
    ui.on_upload_csv(str(path), state)
    ui.on_train(ui.MODEL_GB, 20, 0.1, False, state, progress=no_progress)
    model_path, _ = ui.on_save_model("own_gb", state)
    *_, summary, _, _, _ = ui.on_compare([], [model_path], False, ui.AppState())
    assert "обучена не на стандартном наборе" in summary


# --- БР-20: русские подписи ---------------------------------------------------


def test_metric_names_in_russian():
    """Названия метрик в таблицах — на русском (аббревиатуры F1 и ROC-AUC допустимы)."""
    assert ev.METRIC_NAMES_RU["accuracy"] == "Доля верных ответов"
    assert "Доля верных ответов" in ev.COMPARISON_COLUMNS.values()


def test_category_error_has_russian_labels(clean_df):
    """В сообщении о неизвестной категории допустимые значения подписаны по-русски."""
    client = clean_df[prep.MODEL_FEATURES].head(1).copy()
    client["Card_Category"] = "Diamond"
    with pytest.raises(data.DataLoadError, match=r"Platinum \(платиновая\)"):
        prep.validate_client_data(client)


def test_categorical_plot_has_russian_labels(clean_df):
    """На графике доли оттока по категориям подписи значений — на русском."""
    figure = viz.plot_categorical_churn(clean_df, ["Gender", "Card_Category"])
    labels = {t.get_text() for ax in figure.axes for t in ax.get_yticklabels()}
    assert {"женский", "мужской", "синяя", "платиновая"} <= labels
    assert not labels & {"F", "M", "Blue", "Platinum"}
