# -*- coding: utf-8 -*-
"""
Модуль оценки качества моделей прогнозирования оттока.

Считает метрики по классу «ушёл» (1): Accuracy, F1, полноту (recall),
точность (precision), ROC-AUC, а также матрицу ошибок. Содержит базовую
линию «все клиенты остаются» и сохранение метрик в results/metrics.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data import PROJECT_ROOT

# Папка с результатами и файл с таблицей метрик
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_FILE = RESULTS_DIR / "metrics.csv"

# Порог решения по умолчанию: вероятность ухода >= 0.5 — «уйдёт»
DEFAULT_THRESHOLD = 0.5

# Русские названия метрик для таблиц и графиков
METRIC_NAMES_RU = {
    "accuracy": "Accuracy",
    "f1": "F1 (ушёл)",
    "recall": "Полнота (ушёл)",
    "precision": "Точность (ушёл)",
    "roc_auc": "ROC-AUC",
}


def probabilities_to_labels(y_prob, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """Переводит вероятности ухода в метки 0/1 по порогу решения."""
    return (np.asarray(y_prob, dtype=float) >= threshold).astype(int)


def compute_metrics(y_true, y_prob, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """
    Считает метрики качества по классу «ушёл».

    Формулы (TP, FP, FN, TN — элементы матрицы ошибок):
      Accuracy  = (TP + TN) / (TP + TN + FP + FN)
      Precision = TP / (TP + FP)       — точность по классу «ушёл»
      Recall    = TP / (TP + FN)       — полнота по классу «ушёл»
      F1        = 2 · P · R / (P + R)  — гармоническое среднее точности и полноты
      ROC-AUC   — площадь под ROC-кривой (качество ранжирования вероятностей)

    :param y_true: истинные метки (0/1)
    :param y_prob: вероятности ухода (от 0 до 1)
    :param threshold: порог решения
    :return: словарь метрик
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    y_pred = probabilities_to_labels(y_prob, threshold)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
    }
    # ROC-AUC не определена, если в выборке только один класс
    # или все вероятности одинаковые (как у базовой линии)
    if len(np.unique(y_true)) < 2 or np.allclose(y_prob, y_prob[0]):
        metrics["roc_auc"] = 0.5
    else:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
    return {name: float(value) for name, value in metrics.items()}


def get_confusion_matrix(y_true, y_prob, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """
    Возвращает матрицу ошибок 2×2: строки — истинный класс, столбцы — прогноз.

    [[TN, FP],
     [FN, TP]]
    """
    y_pred = probabilities_to_labels(y_prob, threshold)
    return confusion_matrix(np.asarray(y_true).astype(int).ravel(), y_pred, labels=[0, 1])


def baseline_probabilities(n: int) -> np.ndarray:
    """
    Прогноз базовой линии «все остаются»: вероятность ухода 0 для каждого клиента.

    Такая «модель» даёт Accuracy около 84% (доля оставшихся), но не находит
    ни одного ушедшего клиента — это нижняя граница для сравнения.
    """
    return np.zeros(n, dtype=float)


def evaluate_baseline(y_true) -> dict:
    """Считает метрики базовой линии «все остаются»."""
    return compute_metrics(y_true, baseline_probabilities(len(y_true)))


def metrics_row(name: str, metrics: dict, **extra) -> dict:
    """Формирует строку таблицы метрик: модель, метрики и доп. поля (время и т.п.)."""
    row = {"model": name}
    row.update({key: round(value, 4) for key, value in metrics.items()})
    row.update(extra)
    return row


def save_metrics(rows, path=METRICS_FILE) -> Path:
    """
    Сохраняет таблицу метрик в CSV-файл (results/metrics.csv).

    Если в файле уже есть строка модели с тем же именем и выборкой,
    она заменяется новой.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(list(rows))
    if path.exists():
        old = pd.read_csv(path)
        keys = ["model", "dataset"] if "dataset" in new.columns else ["model"]
        merged = pd.concat([old, new], ignore_index=True)
        new = merged.drop_duplicates(subset=keys, keep="last")
    new.to_csv(path, index=False, encoding="utf-8")
    return path


def find_best_threshold(y_true, y_prob, low: float = 0.05, high: float = 0.95,
                        step: float = 0.01) -> tuple[float, float, pd.DataFrame]:
    """
    Подбирает порог решения, при котором F1 по классу «ушёл» максимальна.

    Порог подбирается ТОЛЬКО на проверочной выборке: тестовая выборка
    остаётся независимой для итоговой оценки.

    :return: (лучший порог, F1 при нём, таблица «порог — точность — полнота — F1»)
    """
    rows = []
    for threshold in np.arange(low, high + step / 2, step):
        metrics = compute_metrics(y_true, y_prob, float(threshold))
        rows.append({"threshold": round(float(threshold), 2), "precision": metrics["precision"],
                     "recall": metrics["recall"], "f1": metrics["f1"]})
    table = pd.DataFrame(rows)
    # При равных F1 берём порог, ближайший к 0.5 (более «нейтральный»)
    table["distance"] = (table["threshold"] - 0.5).abs()
    best = table.sort_values(["f1", "distance"], ascending=[False, True]).iloc[0]
    return float(best["threshold"]), float(best["f1"]), table.drop(columns="distance")


# Файл сравнительной таблицы моделей
COMPARISON_FILE = RESULTS_DIR / "comparison.csv"

# Порядок и русские названия столбцов сравнительной таблицы
COMPARISON_COLUMNS = {
    "model": "Модель",
    "f1": "F1 (ушёл)",
    "recall": "Полнота (ушёл)",
    "precision": "Точность (ушёл)",
    "accuracy": "Accuracy",
    "roc_auc": "ROC-AUC",
    "threshold": "Порог",
    "training_time_sec": "Время обучения, с",
}


def compare_models(entries, x_test, y_test, include_baseline: bool = True) -> pd.DataFrame:
    """
    Считает метрики нескольких моделей на тестовой выборке и сводит их в таблицу.

    :param entries: список (название, объект LoadedModel)
    :param x_test: матрица признаков тестовой выборки
    :param y_test: истинные метки тестовой выборки
    :param include_baseline: добавить строку базовой линии «все остаются»
    :return: таблица с русскими названиями столбцов
    """
    rows = []
    if include_baseline:
        row = metrics_row("Базовая линия «все остаются»", evaluate_baseline(y_test))
        row.update(threshold=DEFAULT_THRESHOLD, training_time_sec=0.0)
        rows.append(row)
    for name, loaded in entries:
        probabilities = loaded.predict_proba(x_test)
        metrics = compute_metrics(y_test, probabilities, loaded.threshold)
        time_sec = loaded.info.get("extra", {}).get("training_time_sec", float("nan"))
        row = metrics_row(name, metrics)
        row.update(threshold=round(loaded.threshold, 2), training_time_sec=round(float(time_sec), 2))
        rows.append(row)
    table = pd.DataFrame(rows)[list(COMPARISON_COLUMNS)]
    return table.rename(columns=COMPARISON_COLUMNS)


def save_comparison(table: pd.DataFrame, path=COMPARISON_FILE) -> Path:
    """Сохраняет сравнительную таблицу моделей в CSV (кодировка UTF-8 с BOM для Excel)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8-sig")
    return path
