# -*- coding: utf-8 -*-
"""Модульные тесты подготовки выборок (src/preprocessing.py)."""

import numpy as np
import pytest

from src import preprocessing as prep


def test_split_sizes_and_stratification(clean_df):
    """Разбиение 60/20/20, выборки не пересекаются, доля ушедших одинакова."""
    split = prep.split_dataset(clean_df)
    sizes = {name: len(idx) for name, idx in split.items()}
    assert sizes == {"train": 6075, "valid": 2026, "test": 2026}
    all_idx = split["train"] + split["valid"] + split["test"]
    assert len(set(all_idx)) == len(clean_df)
    for idx in split.values():
        assert clean_df.loc[idx, "Attrition_Flag"].mean() == pytest.approx(0.1607, abs=0.002)


def test_split_is_reproducible(clean_df):
    """Одинаковый random_state даёт одинаковое разбиение и совпадает с файлом."""
    assert prep.split_dataset(clean_df) == prep.split_dataset(clean_df)
    assert prep.split_dataset(clean_df) == prep.load_split_indices()


def test_preprocessor_output(prepared):
    """35 признаков после преобразования; числовые признаки отмасштабированы."""
    x_train = prepared["X_train"]
    assert x_train.shape == (6075, 35)
    assert x_train.dtype == np.float32
    numeric = x_train[:, : len(prep.NUMERIC_FEATURES)]
    assert np.allclose(numeric.mean(axis=0), 0, atol=1e-5)
    assert np.allclose(numeric.std(axis=0), 1, atol=1e-3)


def test_one_hot_rows_sum(prepared):
    """В каждой строке ровно одна единица на каждый категориальный признак."""
    one_hot = prepared["X_test"][:, len(prep.NUMERIC_FEATURES):]
    assert np.allclose(one_hot.sum(axis=1), len(prep.CATEGORICAL_FEATURES))


def test_dataloader_batches(prepared):
    """DataLoader выдаёт пакеты по 64 строки с метками формы (N, 1)."""
    loader = prep.make_dataloader(prepared["X_train"], prepared["y_train"], shuffle=True)
    features, labels = next(iter(loader))
    assert tuple(features.shape) == (64, 35)
    assert tuple(labels.shape) == (64, 1)


def test_validate_client_data_accepts_comma_decimal(clean_df):
    """Число с запятой («0,5») принимается как десятичное."""
    client = clean_df[prep.MODEL_FEATURES].head(1).astype(object)
    client.loc[client.index[0], "Avg_Utilization_Ratio"] = "0,5"
    checked = prep.validate_client_data(client)
    assert checked["Avg_Utilization_Ratio"].iloc[0] == 0.5
