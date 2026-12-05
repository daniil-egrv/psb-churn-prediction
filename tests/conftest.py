# -*- coding: utf-8 -*-
"""
Общие настройки и фикстуры автотестов pytest.

Фикстуры готовят данные один раз на весь сеанс тестов, чтобы тесты
выполнялись быстро.
"""

import sys
from pathlib import Path

import pytest

# Добавляем корень проекта в путь поиска модулей, чтобы импортировать пакет src
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import data, preprocessing  # noqa: E402


@pytest.fixture(scope="session")
def raw_df():
    """Исходный набор BankChurners из локальной копии."""
    return data.load_local()


@pytest.fixture(scope="session")
def clean_df(raw_df):
    """Очищенный набор: без служебных столбцов, целевой признак 0/1."""
    return data.prepare_dataset(raw_df)


@pytest.fixture(scope="session")
def prepared(clean_df):
    """Выборки по сохранённым индексам, преобразованные сохранённым преобразователем."""
    return preprocessing.prepare_data(
        clean_df, split=preprocessing.load_split_indices(),
        preprocessor=preprocessing.load_preprocessor(),
    )


@pytest.fixture()
def clients_csv(tmp_path, raw_df):
    """CSV-файл с 15 клиентами в формате исходного набора."""
    path = tmp_path / "clients.csv"
    raw_df.sample(15, random_state=0).to_csv(path, index=False)
    return path


@pytest.fixture(autouse=True)
def close_figures():
    """Закрывает рисунки matplotlib после каждого теста, чтобы не копить их в памяти."""
    yield
    import matplotlib.pyplot as plt
    plt.close("all")
