# -*- coding: utf-8 -*-
"""
Модуль подготовки выборок для обучения моделей прогнозирования оттока.

Выполняет стратифицированное разбиение набора на обучающую (60%),
проверочную (20%) и тестовую (20%) выборки.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data import TARGET_COLUMN

# Фиксированное зерно генератора случайных чисел: при повторном запуске
# разбиение и обучение дают те же результаты
RANDOM_STATE = 42

# Доли выборок: 60% — обучение, 20% — проверка, 20% — тест
TRAIN_SIZE = 0.6
VALID_SIZE = 0.2
TEST_SIZE = 0.2


def split_dataset(df: pd.DataFrame, random_state: int = RANDOM_STATE) -> dict:
    """
    Делит набор на обучающую, проверочную и тестовую выборки со стратификацией.

    Стратификация сохраняет одинаковую долю ушедших клиентов (около 16%)
    во всех трёх выборках.

    :param df: очищенный набор с целевым столбцом
    :param random_state: зерно генератора случайных чисел
    :return: словарь {"train": индексы, "valid": индексы, "test": индексы}
    """
    indices = df.index.to_numpy()
    target = df[TARGET_COLUMN].to_numpy()
    # Шаг 1: отделяем тестовую выборку (20% от всего набора)
    rest_idx, test_idx = train_test_split(
        indices, test_size=TEST_SIZE, stratify=target, random_state=random_state
    )
    # Шаг 2: из оставшихся 80% отделяем проверочную выборку
    # (0.2 / 0.8 = 0.25 от остатка = 20% от всего набора)
    valid_share = VALID_SIZE / (1 - TEST_SIZE)
    train_idx, valid_idx = train_test_split(
        rest_idx,
        test_size=valid_share,
        stratify=df.loc[rest_idx, TARGET_COLUMN],
        random_state=random_state,
    )
    # Сортируем индексы, чтобы файл разбиения было удобно читать
    return {
        "train": sorted(int(i) for i in train_idx),
        "valid": sorted(int(i) for i in valid_idx),
        "test": sorted(int(i) for i in test_idx),
    }


# ---------------------------------------------------------------------------
# Сохранение и загрузка индексов разбиения
# ---------------------------------------------------------------------------

import json  # noqa: E402
from pathlib import Path  # noqa: E402

from src.data import DATA_DIR  # noqa: E402

# Файл, где хранятся номера строк каждой выборки
SPLIT_FILE = DATA_DIR / "split_indices.json"


def save_split_indices(split: dict, path=SPLIT_FILE, random_state: int = RANDOM_STATE) -> Path:
    """
    Сохраняет индексы строк выборок в JSON-файл.

    :param split: словарь индексов из split_dataset
    :param path: путь к файлу
    :param random_state: зерно, с которым получено разбиение (для справки)
    :return: путь к файлу
    """
    path = Path(path)
    payload = {
        "random_state": random_state,
        "sizes": {name: len(idx) for name, idx in split.items()},
        **split,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def load_split_indices(path=SPLIT_FILE) -> dict:
    """
    Читает индексы выборок из JSON-файла.

    :param path: путь к файлу
    :return: словарь {"train": [...], "valid": [...], "test": [...]}
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {name: payload[name] for name in ("train", "valid", "test")}
