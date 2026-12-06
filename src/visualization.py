# -*- coding: utf-8 -*-
"""
Модуль построения графиков с русскими подписями.

Все функции возвращают объект Figure библиотеки matplotlib и при указании
пути сохраняют рисунок в файл PNG (папка results/figures/).
"""

import sys
from pathlib import Path

import matplotlib

# Вне Jupyter включаем режим без графического окна: рисунки только сохраняются
# в файлы (нужно для работы на сервере и внутри веб-приложения). В тетради
# оставляем встроенный режим, чтобы графики показывались под ячейками.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import data  # noqa: E402

# Папка для сохранения рисунков
FIGURES_DIR = Path(__file__).resolve().parent.parent / "results" / "figures"

# Русские названия признаков (общие для графиков и сообщений об ошибках)
FEATURE_NAMES_RU = data.FEATURE_NAMES_RU
category_label = data.category_label

# Подписи классов целевого признака
CLASS_NAMES = {0: "Остался", 1: "Ушёл"}

# Цвета классов: остался — синий, ушёл — оранжевый
CLASS_COLORS = {0: "#4C72B0", 1: "#DD8452"}


def ru(name: str) -> str:
    """Возвращает русское название признака (или исходное, если перевода нет)."""
    return FEATURE_NAMES_RU.get(name, name)


def _save(fig, path):
    """Сохраняет рисунок в файл, если указан путь, и возвращает рисунок."""
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_class_distribution(df: pd.DataFrame, target: str = "Attrition_Flag", path=None):
    """Столбчатая диаграмма распределения классов «остался / ушёл»."""
    counts = df[target].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        [CLASS_NAMES[k] for k in counts.index],
        counts.values,
        color=[CLASS_COLORS[k] for k in counts.index],
    )
    # Подписываем над столбцами количество и долю клиентов
    for bar, value in zip(bars, counts.values):
        ax.annotate(
            f"{value} ({value / counts.sum():.1%})",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
        )
    ax.set_title("Распределение клиентов по классам")
    ax.set_xlabel("Класс клиента")
    ax.set_ylabel("Количество клиентов")
    ax.set_ylim(0, counts.max() * 1.15)
    fig.tight_layout()
    return _save(fig, path)


def plot_numeric_histograms(df: pd.DataFrame, columns, path=None):
    """Гистограммы распределения числовых признаков (сетка по 4 в ряд)."""
    columns = list(columns)
    n_cols = 4
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3.2 * n_rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, columns):
        ax.hist(df[col], bins=30, color="#4C72B0", edgecolor="white")
        ax.set_title(ru(col), fontsize=10)
        ax.set_ylabel("Клиентов")
    # Лишние пустые оси скрываем
    for ax in axes[len(columns):]:
        ax.set_visible(False)
    fig.suptitle("Гистограммы числовых признаков", fontsize=14)
    fig.tight_layout()
    return _save(fig, path)


def plot_correlation_matrix(df: pd.DataFrame, path=None):
    """Тепловая карта матрицы корреляций Пирсона числовых признаков."""
    corr = df.select_dtypes("number").corr()
    labels = [ru(c) for c in corr.columns]
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    # Подписываем значения коэффициентов в ячейках
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(image, ax=ax, label="Коэффициент корреляции")
    ax.set_title("Матрица корреляций числовых признаков")
    fig.tight_layout()
    return _save(fig, path)


def plot_numeric_by_class(df: pd.DataFrame, columns, target="Attrition_Flag", path=None):
    """Диаграммы размаха числовых признаков в разрезе «ушёл / остался»."""
    columns = list(columns)
    n_cols = 4
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3.4 * n_rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, columns):
        groups = [df.loc[df[target] == k, col] for k in (0, 1)]
        box = ax.boxplot(groups, patch_artist=True, showfliers=False)
        ax.set_xticks([1, 2])
        ax.set_xticklabels([CLASS_NAMES[0], CLASS_NAMES[1]])
        # Раскрашиваем «ящики» цветами классов
        for patch, k in zip(box["boxes"], (0, 1)):
            patch.set_facecolor(CLASS_COLORS[k])
        ax.set_title(ru(col), fontsize=10)
    for ax in axes[len(columns):]:
        ax.set_visible(False)
    fig.suptitle("Числовые признаки в разрезе «ушёл / остался»", fontsize=14)
    fig.tight_layout()
    return _save(fig, path)


def plot_categorical_churn(df: pd.DataFrame, columns, target="Attrition_Flag", path=None):
    """Доля ушедших клиентов по значениям категориальных признаков."""
    columns = list(columns)
    fig, axes = plt.subplots(1, len(columns), figsize=(4 * len(columns), 4))
    axes = np.atleast_1d(axes)
    overall = df[target].mean()
    for ax, col in zip(axes, columns):
        rate = df.groupby(col)[target].mean().sort_values()
        labels = [category_label(value) for value in rate.index]
        ax.barh(labels, rate.values * 100, color=CLASS_COLORS[1])
        # Пунктиром отмечаем среднюю долю оттока по всему набору
        ax.axvline(overall * 100, color="black", linestyle="--", label="Средняя доля")
        ax.set_title(ru(col), fontsize=10)
        ax.set_xlabel("Доля ушедших, %")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Доля ушедших клиентов по категориям", fontsize=14)
    fig.tight_layout()
    return _save(fig, path)


def plot_training_history(history: dict, title: str = "", path=None, best_epoch=None):
    """
    Два графика по эпохам: «Изменение функции потерь» и «Изменение F1».

    :param history: словарь истории обучения из training.train_mlp
    :param title: название модели для заголовка
    :param best_epoch: эпоха, на которой сохранены лучшие веса (отмечается линией)
    """
    epochs = history["epoch"]
    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax_loss.plot(epochs, history["train_loss"], marker="o", markersize=3, label="Обучающая выборка")
    ax_loss.plot(epochs, history["valid_loss"], marker="o", markersize=3, label="Проверочная выборка")
    ax_loss.set_title("Функция потерь по эпохам")
    ax_loss.set_xlabel("Эпоха")
    ax_loss.set_ylabel("Потери (BCE)")
    ax_f1.plot(epochs, history["train_f1"], marker="o", markersize=3, label="Обучающая выборка")
    ax_f1.plot(epochs, history["valid_f1"], marker="o", markersize=3, label="Проверочная выборка")
    ax_f1.set_title("F1 по классу «ушёл» по эпохам")
    ax_f1.set_xlabel("Эпоха")
    ax_f1.set_ylabel("F1")
    for ax in (ax_loss, ax_f1):
        if best_epoch is not None:
            ax.axvline(best_epoch, color="gray", linestyle="--", label=f"Лучшая эпоха ({best_epoch})")
        ax.grid(alpha=0.3)
        ax.legend()
    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return _save(fig, path)


def plot_loss_curve(history: dict, title: str = "Изменение функции потерь по эпохам", path=None,
                    x_label: str = "Эпоха"):
    """
    Один график потерь по эпохам (используется во вкладке «Обучение» приложения).

    :param x_label: подпись оси X: «Эпоха» для нейросети, число деревьев для бустинга
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["epoch"], history["train_loss"], marker="o", markersize=3, label="Обучающая выборка")
    if history.get("valid_loss"):
        ax.plot(history["epoch"], history["valid_loss"], marker="o", markersize=3, label="Проверочная выборка")
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Потери")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)


def plot_confusion_matrix(matrix, title: str = "Матрица ошибок", path=None):
    """
    Рисует матрицу ошибок 2×2 с количеством и долей клиентов в каждой ячейке.

    Строки — истинный класс, столбцы — прогноз модели.
    """
    matrix = np.asarray(matrix)
    # constrained_layout размещает шкалу цвета так, чтобы она не наезжала на заголовок
    fig, ax = plt.subplots(figsize=(5.6, 4.6), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues")
    labels = [CLASS_NAMES[0], CLASS_NAMES[1]]
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(labels)
    ax.set_xlabel("Прогноз модели")
    ax.set_ylabel("Истинный класс")
    total = matrix.sum()
    # Подписи ячеек: число клиентов и процент от выборки
    names = [["Верно: остался (TN)", "Ложная тревога (FP)"],
             ["Пропуск ухода (FN)", "Верно: ушёл (TP)"]]
    for i in range(2):
        for j in range(2):
            color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            ax.text(j, i, f"{names[i][j]}\n{matrix[i, j]} ({matrix[i, j] / total:.1%})",
                    ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(image, ax=ax, label="Количество клиентов", shrink=0.85)
    fig.suptitle(title, fontsize=12)
    return _save(fig, path)


def plot_threshold_curve(table: pd.DataFrame, best_threshold: float, path=None):
    """График точности, полноты и F1 в зависимости от порога решения."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(table["threshold"], table["precision"], label="Точность (ушёл)")
    ax.plot(table["threshold"], table["recall"], label="Полнота (ушёл)")
    ax.plot(table["threshold"], table["f1"], label="F1 (ушёл)", linewidth=2.5)
    ax.axvline(best_threshold, color="gray", linestyle="--", label=f"Выбранный порог {best_threshold:.2f}")
    ax.set_xlabel("Порог решения")
    ax.set_ylabel("Значение метрики")
    ax.set_title("Подбор порога решения на проверочной выборке")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)


def plot_model_comparison(table: pd.DataFrame, path=None,
                          metrics=("F1 (ушёл)", "Полнота (ушёл)", "Точность (ушёл)", "Доля верных ответов", "ROC-AUC")):
    """
    Столбчатая диаграмма сравнения моделей по метрикам на тестовой выборке.

    :param table: таблица из evaluation.compare_models (русские названия столбцов)
    """
    metrics = [m for m in metrics if m in table.columns]
    n_models = len(table)
    width = 0.8 / max(n_models, 1)
    positions = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(11, 5))
    palette = ["#8C8C8C", "#4C72B0", "#55A868", "#DD8452", "#C44E52", "#8172B3"]
    for i, (_, row) in enumerate(table.iterrows()):
        values = [row[m] for m in metrics]
        bars = ax.bar(positions + i * width - 0.4 + width / 2, values, width,
                      label=row["Модель"], color=palette[i % len(palette)])
        # Подписываем значения над столбцами
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{value:.2f}",
                    ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(positions)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Значение метрики")
    ax.set_title("Сравнение моделей на тестовой выборке")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return _save(fig, path)


def plot_feature_importance(table: pd.DataFrame, title: str = "Важность признаков", path=None, top: int = 17):
    """Горизонтальная диаграмма перестановочной важности признаков (падение ROC-AUC)."""
    table = table.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(table) + 1.2))
    ax.barh([ru(f) for f in table["feature"]], table["importance"], xerr=table["std"],
            color="#4C72B0", ecolor="gray", capsize=3)
    ax.set_xlabel("Падение ROC-AUC при перемешивании признака")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return _save(fig, path)


def plot_roc_curves(curves: dict, path=None):
    """
    ROC-кривые нескольких моделей на одном графике.

    :param curves: {название модели: (fpr, tpr, auc)}
    """
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Случайный прогноз")
    ax.set_xlabel("Доля ложных тревог (FPR)")
    ax.set_ylabel("Доля найденных ушедших (полнота, TPR)")
    ax.set_title("ROC-кривые моделей на тестовой выборке")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return _save(fig, path)


def plot_lift(table: pd.DataFrame, title: str = "Охват ушедших клиентов по группам риска", path=None):
    """Кривая охвата: какую долю ушедших банк найдёт, обзвонив первые N% клиентов списка."""
    shares = np.arange(1, len(table) + 1) * 100 / len(table)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(np.r_[0, shares], np.r_[0, table["Охват ушедших, %"]], marker="o", label="Модель")
    ax.plot([0, 100], [0, 100], linestyle="--", color="gray", label="Случайный выбор клиентов")
    ax.set_xlabel("Доля обзвоненных клиентов (по убыванию риска), %")
    ax.set_ylabel("Доля найденных ушедших, %")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)
