# -*- coding: utf-8 -*-
"""
Модуль подготовки выборок для обучения моделей прогнозирования оттока.

Выполняет:
  * отбор признаков, выбранных по результатам анализа в research.ipynb;
  * стратифицированное разбиение набора на обучающую (60%), проверочную (20%)
    и тестовую (20%) выборки с сохранением индексов строк;
  * кодирование категориальных признаков методом one-hot;
  * проверку данных клиентов перед прогнозом.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from src.data import DATA_DIR, TARGET_COLUMN, DataLoadError

# Фиксированное зерно генератора случайных чисел: при повторном запуске
# разбиение и обучение дают те же результаты
RANDOM_STATE = 42

# Доли выборок: 60% — обучение, 20% — проверка, 20% — тест
TRAIN_SIZE = 0.6
VALID_SIZE = 0.2
TEST_SIZE = 0.2

# Файл, где хранятся номера строк каждой выборки
SPLIT_FILE = DATA_DIR / "split_indices.json"

# Числовые признаки, оставленные после анализа корреляций
# (удалены Avg_Open_To_Buy — дубль кредитного лимита, и Months_on_book —
# сильно связан с возрастом и не связан с оттоком)
NUMERIC_FEATURES = [
    "Customer_Age",
    "Dependent_count",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio",
]

# Категориальные признаки и все допустимые значения каждого из них
# (значение «Unknown» — отдельная категория «нет сведений»)
CATEGORY_VALUES = {
    "Gender": ["F", "M"],
    "Education_Level": [
        "Uneducated",
        "High School",
        "College",
        "Graduate",
        "Post-Graduate",
        "Doctorate",
        "Unknown",
    ],
    "Marital_Status": ["Single", "Married", "Divorced", "Unknown"],
    "Income_Category": [
        "Less than $40K",
        "$40K - $60K",
        "$60K - $80K",
        "$80K - $120K",
        "$120K +",
        "Unknown",
    ],
    "Card_Category": ["Blue", "Silver", "Gold", "Platinum"],
}
CATEGORICAL_FEATURES = list(CATEGORY_VALUES)

# Полный список признаков модели в фиксированном порядке
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ---------------------------------------------------------------------------
# Разбиение на выборки
# ---------------------------------------------------------------------------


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


def get_split_frames(df: pd.DataFrame, split: dict) -> dict:
    """
    Возвращает признаки и целевую метку каждой выборки по индексам разбиения.

    :param df: очищенный набор
    :param split: словарь индексов
    :return: словарь {"train": (X, y), "valid": (X, y), "test": (X, y)}
    """
    frames = {}
    for name, idx in split.items():
        part = df.loc[idx]
        frames[name] = (part[MODEL_FEATURES].reset_index(drop=True),
                        part[TARGET_COLUMN].to_numpy(dtype=np.float32))
    return frames


# ---------------------------------------------------------------------------
# Кодирование категориальных признаков
# ---------------------------------------------------------------------------


def build_categorical_encoder() -> OneHotEncoder:
    """
    Создаёт кодировщик one-hot с заранее заданным списком категорий.

    Список категорий фиксирован, поэтому число столбцов после кодирования
    всегда одинаковое (31 столбец), даже если в выборке встретились не все значения.
    """
    return OneHotEncoder(
        categories=[CATEGORY_VALUES[col] for col in CATEGORICAL_FEATURES],
        handle_unknown="error",
        sparse_output=False,
        dtype=np.float32,
    )
