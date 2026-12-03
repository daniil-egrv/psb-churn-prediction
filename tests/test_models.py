# -*- coding: utf-8 -*-
"""Модульные тесты прогноза, сохранения и загрузки моделей."""

import numpy as np
import pytest
import torch

from src import evaluation as ev
from src import models, training
from src.data import PROJECT_ROOT


@pytest.mark.parametrize("file_name", ["model1.pt", "model2.pt", "model3.joblib"])
def test_saved_models_predict(prepared, file_name):
    """Модели из репозитория дают вероятности от 0 до 1 и Accuracy не ниже 70%."""
    loaded = models.load_model(PROJECT_ROOT / file_name)
    proba = loaded.predict_proba(prepared["X_test"])
    assert proba.shape == (len(prepared["y_test"]),)
    assert ((proba >= 0) & (proba <= 1)).all()
    metrics = ev.compute_metrics(prepared["y_test"], proba, loaded.threshold)
    assert metrics["accuracy"] >= 0.70


def test_model_file_contains_author_and_topic():
    """В файле модели записаны ФИО автора, тема ВКР, архитектура и порог."""
    info = models.load_model(PROJECT_ROOT / "model2.pt").info
    assert info["author"] == "Егоров Даниил Андреевич"
    assert "оттока" in info["thesis_topic"]
    assert len(info["architecture"]["hidden_sizes"]) == 2 and info["architecture"]["batch_norm"]
    assert 0 < info["threshold"] < 1


def test_mlp_architecture_output_shape():
    """Первичная MLP: вход 35, скрытые слои 64 и 32, выход 1 нейрон."""
    net = models.ChurnMLP(35)
    linear_sizes = [m.out_features for m in net.modules() if isinstance(m, torch.nn.Linear)]
    assert linear_sizes == [64, 32, 1]
    assert net(torch.zeros(4, 35)).shape == (4, 1)


def test_mlp_save_load_roundtrip(tmp_path, prepared):
    """Нейросеть после сохранения и загрузки даёт те же прогнозы."""
    net, history, _ = training.train_mlp(prepared, epochs=2, log=lambda s: None)
    before = net.predict_proba(prepared["X_valid"]).numpy()
    path = models.save_mlp(net, tmp_path / "net.pt", threshold=0.4, name="тест")
    loaded = models.load_model(path)
    assert loaded.threshold == pytest.approx(0.4)
    assert np.allclose(loaded.predict_proba(prepared["X_valid"]), before, atol=1e-6)
    assert len(history["valid_f1"]) == 2


def test_sklearn_save_load_roundtrip(tmp_path, prepared):
    """Градиентный бустинг после сохранения и загрузки даёт те же прогнозы."""
    booster, _ = training.train_gradient_boosting(prepared, max_iter=20, log=lambda s: None)
    before = booster.predict_proba(prepared["X_valid"])[:, 1]
    path = models.save_sklearn_model(booster, tmp_path / "gb.joblib")
    assert np.allclose(models.load_model(path).predict_proba(prepared["X_valid"]), before)


def test_training_is_reproducible(prepared):
    """Два обучения с одним random_state дают одинаковые веса."""
    first, _, _ = training.train_mlp(prepared, epochs=2, log=lambda s: None)
    second, _, _ = training.train_mlp(prepared, epochs=2, log=lambda s: None)
    for a, b in zip(first.state_dict().values(), second.state_dict().values()):
        assert torch.equal(a, b)


def test_baseline_metrics(prepared):
    """Базовая линия «все остаются»: Accuracy ≈ 84%, F1 и полнота равны 0."""
    metrics = ev.evaluate_baseline(prepared["y_test"])
    assert metrics["accuracy"] == pytest.approx(0.8396, abs=1e-3)
    assert metrics["f1"] == 0 and metrics["recall"] == 0


def test_find_best_threshold_on_perfect_scores():
    """Подбор порога на идеально разделённых данных даёт F1 = 1."""
    y = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    threshold, f1, table = ev.find_best_threshold(y, proba)
    assert f1 == 1.0 and 0.3 < threshold <= 0.8
    assert len(table) > 10
