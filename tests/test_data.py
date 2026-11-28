# -*- coding: utf-8 -*-
"""Модульные тесты загрузки и очистки данных (src/data.py)."""

import pandas as pd
import pytest

from src import data


def test_local_dataset_shape(raw_df):
    """Локальная копия набора содержит 10 127 строк и 23 столбца."""
    assert raw_df.shape == (10127, 23)


def test_load_dataset_falls_back_to_local(monkeypatch):
    """При недоступной ссылке набор читается из локального файла."""
    def broken(*args, **kwargs):
        raise data.DataLoadError("нет сети")

    monkeypatch.setattr(data, "load_from_url", broken)
    df, source = data.load_dataset()
    assert len(df) == 10127
    assert "локальный файл" in source


def test_drop_service_columns(raw_df):
    """Удаляются CLIENTNUM и оба столбца Naive_Bayes_Classifier_*."""
    result = data.drop_service_columns(raw_df)
    assert "CLIENTNUM" not in result.columns
    assert not any(col.startswith("Naive_Bayes") for col in result.columns)
    assert result.shape[1] == raw_df.shape[1] - 3


def test_encode_target_values(raw_df):
    """«Attrited Customer» = 1, «Existing Customer» = 0, доля ушедших около 16%."""
    encoded = data.encode_target(raw_df)
    assert set(encoded["Attrition_Flag"].unique()) == {0, 1}
    attrited = raw_df["Attrition_Flag"] == "Attrited Customer"
    assert (encoded.loc[attrited, "Attrition_Flag"] == 1).all()
    assert encoded["Attrition_Flag"].mean() == pytest.approx(0.1607, abs=0.001)


def test_prepare_dataset_columns(clean_df):
    """После очистки остаются 19 признаков и целевой столбец, пропусков нет."""
    assert list(clean_df.columns) == data.REQUIRED_TRAIN_COLUMNS
    assert clean_df.isna().sum().sum() == 0


def test_user_csv_with_semicolon(tmp_path, raw_df):
    """CSV-файл с разделителем «;» читается так же, как с запятой."""
    path = tmp_path / "semicolon.csv"
    raw_df.head(5).to_csv(path, sep=";", index=False)
    loaded = data.load_user_csv(path)
    assert loaded.shape == (5, 23)


def test_save_and_reload_dataset(tmp_path, clean_df):
    """Сохранённый набор читается обратно без изменений."""
    path = data.save_dataset(clean_df.head(100), tmp_path / "sub" / "saved.csv")
    reloaded = data.load_user_csv(path)
    pd.testing.assert_frame_equal(reloaded, clean_df.head(100), check_dtype=False)
