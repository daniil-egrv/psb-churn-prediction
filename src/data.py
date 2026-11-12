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

# Путь к локальной копии набора, которая хранится в репозитории
LOCAL_CSV = DATA_DIR / "BankChurners.csv"


def load_local(path: Path = LOCAL_CSV) -> pd.DataFrame:
    """
    Читает локальную копию набора данных из папки data/.

    :param path: путь к CSV-файлу
    :return: таблица pandas с исходными данными
    """
    return pd.read_csv(path)


def load_dataset(url: str = DATA_URL, local_path: Path = LOCAL_CSV) -> tuple[pd.DataFrame, str]:
    """
    Загружает набор по ссылке, а при недоступной ссылке — из локального файла.

    :return: пара (таблица, описание источника)
    """
    try:
        # Основной способ — прямая загрузка по ссылке
        return load_from_url(url), f"ссылка {url}"
    except Exception:
        # Запасной способ — локальная копия в репозитории
        return load_local(local_path), f"локальный файл {local_path}"


def load_user_csv(path) -> pd.DataFrame:
    """
    Загружает CSV-файл пользователя с диска (например, выгрузку клиентов).

    :param path: путь к файлу на диске
    :return: таблица pandas
    """
    # Автоматически определяем разделитель (запятая или точка с запятой)
    return pd.read_csv(path, sep=None, engine="python")


def save_dataset(df: pd.DataFrame, path) -> Path:
    """
    Сохраняет набор данных в CSV-файл в кодировке UTF-8.

    :param df: таблица для сохранения
    :param path: путь к файлу
    :return: путь к сохранённому файлу
    """
    path = Path(path)
    # Создаём папку назначения, если её ещё нет
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return path
