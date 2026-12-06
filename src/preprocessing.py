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

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data import DATA_DIR, PROJECT_ROOT, TARGET_COLUMN, DataLoadError, category_label, field_name

# Фиксированное зерно генератора случайных чисел: при повторном запуске
# разбиение и обучение дают те же результаты
RANDOM_STATE = 42

# Доли выборок: 60% — обучение (остаток), 20% — проверка, 20% — тест
VALID_SIZE = 0.2
TEST_SIZE = 0.2

# Файл, где хранятся номера строк каждой выборки
SPLIT_FILE = DATA_DIR / "split_indices.json"

# Размер пакета (batch) при обучении нейросети
BATCH_SIZE = 64

# Файл обученного преобразователя признаков (кодировщик + масштабирование)
PREPROCESSOR_FILE = PROJECT_ROOT / "preprocessor.joblib"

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

# Допустимые границы числовых признаков (включительно); None — без границы.
# Возраст держателя карты — от 18 до 100 лет, количества и суммы не могут быть
# отрицательными, число месяцев за год — не больше 12, коэффициент загрузки
# кредитного лимита — доля от 0 до 1.
NUMERIC_RANGES = {
    "Customer_Age": (18, 100),
    "Dependent_count": (0, None),
    "Total_Relationship_Count": (0, None),
    "Months_Inactive_12_mon": (0, 12),
    "Contacts_Count_12_mon": (0, None),
    "Credit_Limit": (0, None),
    "Total_Revolving_Bal": (0, None),
    "Total_Amt_Chng_Q4_Q1": (0, None),
    "Total_Trans_Amt": (0, None),
    "Total_Trans_Ct": (0, None),
    "Total_Ct_Chng_Q4_Q1": (0, None),
    "Avg_Utilization_Ratio": (0, 1),
}

# Счётные признаки: число лет, человек, продуктов, месяцев, обращений и операций —
# допускаются только целые значения (45, а не 45,5)
INTEGER_FEATURES = [
    "Customer_Age",
    "Dependent_count",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Total_Trans_Ct",
]

# Минимальный размер набора для обучения: чтобы стратифицированное разбиение
# 60/20/20 было возможно, в каждом классе должно быть не меньше 10 клиентов
MIN_TRAIN_ROWS = 50
MIN_CLASS_ROWS = 10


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
    всегда одинаковое (23 столбца), даже если в выборке встретились не все значения.
    """
    return OneHotEncoder(
        categories=[CATEGORY_VALUES[col] for col in CATEGORICAL_FEATURES],
        handle_unknown="error",
        sparse_output=False,
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# Масштабирование числовых признаков и общий преобразователь
# ---------------------------------------------------------------------------


def build_preprocessor() -> ColumnTransformer:
    """
    Создаёт преобразователь признаков: StandardScaler для числовых признаков
    и one-hot для категориальных.

    StandardScaler приводит каждый числовой признак к среднему 0 и
    стандартному отклонению 1: z = (x - μ) / σ. Это важно для нейросети,
    иначе признаки с большими значениями (кредитный лимит — тысячи) подавляют
    признаки с малыми (загрузка лимита — от 0 до 1).
    """
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", build_categorical_encoder(), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def fit_preprocessor(x_train: pd.DataFrame) -> ColumnTransformer:
    """
    Обучает преобразователь только на обучающей выборке.

    Средние и отклонения считаются только по обучающей части, чтобы сведения
    о проверочной и тестовой выборках не «просочились» в модель.
    """
    preprocessor = build_preprocessor()
    preprocessor.fit(x_train[MODEL_FEATURES])
    return preprocessor


def transform_features(preprocessor: ColumnTransformer, x: pd.DataFrame) -> np.ndarray:
    """Преобразует таблицу признаков в числовую матрицу float32 для моделей."""
    return preprocessor.transform(x[MODEL_FEATURES]).astype(np.float32)


def get_feature_names(preprocessor: ColumnTransformer) -> list:
    """Возвращает названия столбцов матрицы после преобразования."""
    return list(preprocessor.get_feature_names_out())


def save_preprocessor(preprocessor: ColumnTransformer, path=PREPROCESSOR_FILE) -> Path:
    """Сохраняет обученный преобразователь в файл joblib."""
    path = Path(path)
    joblib.dump(preprocessor, path)
    return path


def load_preprocessor(path=PREPROCESSOR_FILE) -> ColumnTransformer:
    """
    Загружает преобразователь из файла joblib.

    :raises DataLoadError: если файла нет или он повреждён
    """
    path = Path(path)
    if not path.exists():
        raise DataLoadError(f"Файл преобразователя «{path.name}» не найден.")
    try:
        return joblib.load(path)
    except Exception as exc:
        raise DataLoadError(f"Файл преобразователя «{path.name}» повреждён.") from exc


# ---------------------------------------------------------------------------
# Проверка данных клиентов перед прогнозом
# ---------------------------------------------------------------------------


def describe_range(low, high) -> str:
    """Текст допустимого диапазона для сообщения об ошибке."""
    def fmt(value):
        return f"{value:g}"
    if high is None:
        return f"не меньше {fmt(low)}"
    if low is None:
        return f"не больше {fmt(high)}"
    return f"от {fmt(low)} до {fmt(high)}"


def validate_client_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Проверяет таблицу клиентов перед прогнозом и приводит типы.

    Проверки: наличие всех признаков модели, числа в числовых полях без
    пропусков, допустимые значения категорий.

    :param df: таблица клиентов (одна или несколько строк)
    :return: таблица только с признаками модели в нужном порядке
    :raises DataLoadError: с описанием первой найденной проблемы на русском
    """
    if df is None or len(df) == 0:
        raise DataLoadError("Нет данных клиентов для прогноза.")
    missing = [col for col in MODEL_FEATURES if col not in df.columns]
    if missing:
        raise DataLoadError(
            "В данных нет нужных столбцов: " + ", ".join(missing[:8])
            + (" и др." if len(missing) > 8 else "") + "."
        )
    result = df[MODEL_FEATURES].copy()
    # Числовые поля: пытаемся превратить в числа, запятую считаем десятичным знаком
    for col in NUMERIC_FEATURES:
        as_text = result[col].astype(str).str.strip().str.replace(",", ".", regex=False)
        converted = pd.to_numeric(as_text, errors="coerce")
        # Пустые значения и текст числом не считаются, бесконечность (inf) — тоже
        not_number = converted.isna().to_numpy()
        infinite = ~not_number & ~np.isfinite(converted.fillna(0).to_numpy(dtype=float))
        for bad_rows, expected in ((not_number, "число"), (infinite, "конечное число")):
            if bad_rows.any():
                row = int(np.flatnonzero(bad_rows)[0]) + 1
                value = df[col].iloc[row - 1]
                raise DataLoadError(
                    f"В поле «{field_name(col)}» (строка {row}) должно быть {expected}, "
                    f"а указано «{value}»."
                )
        converted = converted.astype(float)
        low, high = NUMERIC_RANGES[col]
        out_of_range = np.zeros(len(converted), dtype=bool)
        if low is not None:
            out_of_range |= converted.to_numpy() < low
        if high is not None:
            out_of_range |= converted.to_numpy() > high
        if out_of_range.any():
            row = int(np.flatnonzero(out_of_range)[0]) + 1
            value = df[col].iloc[row - 1]
            raise DataLoadError(
                f"В поле «{field_name(col)}» (строка {row}) значение «{value}» вне допустимого "
                f"диапазона: {describe_range(low, high)}."
            )
        if col in INTEGER_FEATURES:
            fractional = (converted % 1 != 0).to_numpy()
            if fractional.any():
                row = int(np.flatnonzero(fractional)[0]) + 1
                value = df[col].iloc[row - 1]
                raise DataLoadError(
                    f"В поле «{field_name(col)}» (строка {row}) должно быть целое число, "
                    f"а указано «{value}»."
                )
        result[col] = converted
    # Категориальные поля: значение должно входить в известный список
    for col, allowed in CATEGORY_VALUES.items():
        values = result[col].astype(str).str.strip()
        unknown = sorted(set(values) - set(allowed))
        if unknown:
            raise DataLoadError(
                f"Неизвестное значение «{unknown[0]}» в поле «{field_name(col)}». "
                f"Допустимые значения: "
                + ", ".join(f"{value} ({category_label(value)})" for value in allowed) + "."
            )
        result[col] = values
    return result.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Тензоры PyTorch и загрузчики пакетов
# ---------------------------------------------------------------------------


def to_tensor_dataset(x: np.ndarray, y: np.ndarray) -> TensorDataset:
    """
    Упаковывает матрицу признаков и метки в TensorDataset.

    Метки приводятся к форме (N, 1), как выход нейросети с одним нейроном.
    """
    features = torch.as_tensor(x, dtype=torch.float32)
    labels = torch.as_tensor(y, dtype=torch.float32).reshape(-1, 1)
    return TensorDataset(features, labels)


def make_dataloader(
    x: np.ndarray, y: np.ndarray, batch_size: int = BATCH_SIZE,
    shuffle: bool = False, seed: int = RANDOM_STATE, drop_last: bool = False,
) -> DataLoader:
    """
    Создаёт загрузчик DataLoader, который выдаёт данные пакетами.

    Для обучающей выборки пакеты перемешиваются (shuffle=True) с фиксированным
    генератором, чтобы порядок был воспроизводимым; drop_last=True отбрасывает
    неполный последний пакет.
    """
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        to_tensor_dataset(x, y), batch_size=batch_size, shuffle=shuffle, generator=generator,
        drop_last=drop_last,
    )


def check_training_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Проверяет очищенный набор перед разбиением и обучением.

    Признаки проверяются так же, как данные клиентов перед прогнозом (числа,
    конечные значения, диапазоны, известные категории). Дополнительно
    проверяется, что в наборе достаточно строк и есть оба класса.

    :param df: очищенный набор (результат data.prepare_dataset)
    :return: тот же набор с признаками, приведёнными к нужным типам
    :raises DataLoadError: с описанием проблемы на русском языке
    """
    features = validate_client_data(df)
    features.index = df.index
    result = df.copy()
    result[MODEL_FEATURES] = features
    if len(result) < MIN_TRAIN_ROWS:
        raise DataLoadError(
            f"В наборе {len(result)} строк. Для разбиения на обучающую, проверочную "
            f"и тестовую выборки нужно не меньше {MIN_TRAIN_ROWS} строк."
        )
    counts = result[TARGET_COLUMN].value_counts()
    for label, name in ((0, "оставшихся"), (1, "ушедших")):
        if counts.get(label, 0) < MIN_CLASS_ROWS:
            raise DataLoadError(
                f"В наборе {counts.get(label, 0)} {name} клиентов. Для обучения и проверки "
                f"нужно не меньше {MIN_CLASS_ROWS} клиентов каждого класса."
            )
    return result


def prepare_data(df: pd.DataFrame, split: dict | None = None, preprocessor=None) -> dict:
    """
    Полная подготовка данных к обучению: разбиение, преобразование признаков.

    :param df: очищенный набор (результат data.prepare_dataset)
    :param split: индексы выборок; если не заданы — читаются из файла,
        а при его отсутствии вычисляются заново
    :param preprocessor: готовый преобразователь; если не задан — обучается
        на обучающей выборке
    :return: словарь с матрицами X_*, метками y_*, исходными таблицами и преобразователем
    """
    if split is None:
        split = load_split_indices() if SPLIT_FILE.exists() else split_dataset(df)
    frames = get_split_frames(df, split)
    if preprocessor is None:
        # В каждой паре (X, y) под индексом 0 лежит таблица признаков X.
        # Средние и стандартные отклонения считаем только по обучающим данным.
        # Затем применяем те же значения к проверочной и тестовой выборкам.
        preprocessor = fit_preprocessor(frames["train"][0])
    prepared = {"preprocessor": preprocessor, "split": split,
                "feature_names": get_feature_names(preprocessor)}
    for name, (x_frame, y) in frames.items():
        prepared[f"X_{name}"] = transform_features(preprocessor, x_frame)
        prepared[f"y_{name}"] = y
        prepared[f"frame_{name}"] = x_frame
    return prepared
