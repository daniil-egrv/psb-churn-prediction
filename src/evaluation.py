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
    "accuracy": "Доля верных ответов",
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
    # ROC-AUC считается всегда. Если в выборке только один класс, метрика
    # не определена (NaN); при выводе она показывается как «не определена».
    # Одинаковые вероятности для всех клиентов (базовая линия) дают
    # законное значение 0.5: модель не различает классы.
    if len(np.unique(y_true)) < 2:
        metrics["roc_auc"] = float("nan")
    else:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
    return {name: float(value) for name, value in metrics.items()}


def format_metric(value, digits: int = 4) -> str:
    """Значение метрики для вывода: число или «не определена» для NaN."""
    if value is None or not np.isfinite(value):
        return "не определена"
    return f"{value:.{digits}f}"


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
    # Несколько порогов могут дать одинаковый F1. Например, если между
    # 0,61 и 0,62 нет прогнозов, сдвиг порога может не изменить ни одного решения.
    # При равенстве выбираем порог, ближайший к стандартному значению 0,5.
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
    "accuracy": "Доля верных ответов",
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


# ---------------------------------------------------------------------------
# Важность признаков и кривые качества
# ---------------------------------------------------------------------------


def permutation_importance(loaded, x: np.ndarray, y, feature_groups: dict,
                           n_repeats: int = 5, seed: int = 42) -> pd.DataFrame:
    """
    Перестановочная важность признаков: насколько падает ROC-AUC модели, если
    случайно перемешать значения одного исходного признака.

    Для категориальных признаков перемешиваются сразу все его one-hot столбцы,
    поэтому важность считается по исходным признакам, а не по столбцам матрицы.
    Метод не зависит от типа модели и подходит и для нейросети, и для бустинга.

    :param loaded: модель (объект с методом predict_proba)
    :param x: матрица признаков (например, проверочная выборка)
    :param y: истинные метки
    :param feature_groups: {исходный признак: [номера столбцов матрицы]}
    :param n_repeats: сколько раз повторять перемешивание
    :return: таблица «признак — среднее падение ROC-AUC — отклонение»
    """
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, loaded.predict_proba(x))
    rows = []
    for feature, columns in feature_groups.items():
        drops = []
        for _ in range(n_repeats):
            shuffled = x.copy()
            order = rng.permutation(len(x))
            # Перемешиваем строки сразу во всех столбцах признака
            shuffled[:, columns] = x[order][:, columns]
            drops.append(base - roc_auc_score(y, loaded.predict_proba(shuffled)))
        rows.append({"feature": feature, "importance": float(np.mean(drops)),
                     "std": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)


def feature_groups_from_names(feature_names, numeric, categorical) -> dict:
    """
    Сопоставляет исходным признакам номера столбцов матрицы после преобразования.

    Названия one-hot столбцов имеют вид «Gender_F», «Card_Category_Blue».
    """
    groups = {}
    for i, name in enumerate(feature_names):
        if name in numeric:
            groups[name] = [i]
            continue
        for col in categorical:
            if name.startswith(col + "_"):
                groups.setdefault(col, []).append(i)
                break
    return groups


def roc_points(y_true, y_prob) -> tuple[np.ndarray, np.ndarray]:
    """Точки ROC-кривой: доля ложных тревог (FPR) и доля найденных ушедших (TPR)."""
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(np.asarray(y_true).astype(int), np.asarray(y_prob, dtype=float))
    return fpr, tpr


def lift_table(y_true, y_prob, n_groups: int = 10) -> pd.DataFrame:
    """
    Таблица лифта по децилям риска: клиенты сортируются по вероятности ухода
    и делятся на равные группы. Показывает, какую долю всех ушедших банк
    охватит, если обзвонит первые 10%, 20%, … клиентов из списка модели.

    :return: таблица «группа — клиентов — ушедших — доля оттока — охват ушедших, % — лифт»
    """
    order = np.argsort(-np.asarray(y_prob, dtype=float))
    y_sorted = np.asarray(y_true).astype(int)[order]
    groups = np.array_split(y_sorted, n_groups)
    total_churn = y_sorted.sum()
    overall_rate = y_sorted.mean()
    rows, cumulative = [], 0
    for i, group in enumerate(groups, start=1):
        cumulative += group.sum()
        rate = group.mean() if len(group) else 0.0
        rows.append({
            "Группа риска": f"{(i - 1) * 100 // n_groups}–{i * 100 // n_groups}%",
            "Клиентов": len(group),
            "Ушедших": int(group.sum()),
            "Доля оттока, %": round(rate * 100, 1),
            "Охват ушедших, %": round(cumulative / total_churn * 100, 1) if total_churn else 0.0,
            "Лифт": round(rate / overall_rate, 2) if overall_rate else 0.0,
        })
    return pd.DataFrame(rows)
