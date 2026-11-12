# -*- coding: utf-8 -*-
"""
Модуль работы с набором данных о держателях кредитных карт.

Источник данных — открытый учебный набор Credit Card Customers (BankChurners)
с Kaggle (лицензия CC0). Модуль отвечает за загрузку набора по прямой ссылке.
"""

import io
import urllib.request
from pathlib import Path

import pandas as pd

# Прямая ссылка на CSV-файл набора (зеркало набора Kaggle на Hugging Face)
DATA_URL = (
    "https://huggingface.co/datasets/Daniel-1109/bank_churners/"
    "resolve/main/BankChurners.csv"
)

# Корневая папка проекта и папка с данными (вычисляем от расположения модуля,
# чтобы код работал при запуске из любой рабочей папки)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Время ожидания ответа сервера при загрузке по ссылке, в секундах
DOWNLOAD_TIMEOUT = 30


def load_from_url(url: str = DATA_URL, timeout: int = DOWNLOAD_TIMEOUT) -> pd.DataFrame:
    """
    Загружает CSV-файл набора данных по прямой ссылке.

    :param url: адрес CSV-файла
    :param timeout: время ожидания ответа сервера в секундах
    :return: таблица pandas с исходными данными
    """
    # Указываем заголовок User-Agent: некоторые серверы отклоняют запросы без него
    request = urllib.request.Request(url, headers={"User-Agent": "churn-service/1.0"})
    # Скачиваем содержимое файла целиком в память
    with urllib.request.urlopen(request, timeout=timeout) as response:
        content = response.read()
    # Читаем байты как CSV-таблицу
    return pd.read_csv(io.BytesIO(content))
