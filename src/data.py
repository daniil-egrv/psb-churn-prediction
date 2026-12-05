# -*- coding: utf-8 -*-
"""
Модуль работы с набором данных о держателях кредитных карт.

Источник данных — открытый учебный набор Credit Card Customers (BankChurners)
с Kaggle (лицензия CC0). Модуль отвечает за:
  * загрузку набора по прямой ссылке;
  * чтение локальной копии из папки data/, если ссылка недоступна;
  * загрузку CSV-файла пользователя с диска;
  * проверку структуры таблицы и понятные сообщения об ошибках на русском;
  * сохранение набора в файл.
"""

import csv
import io
import socket
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

# Прямая ссылка на CSV-файл набора (зеркало набора Kaggle на Hugging Face)
DATA_URL = (
    "https://huggingface.co/datasets/Daniel-1109/bank_churners/"
    "resolve/main/BankChurners.csv"
)

# Страница первоисточника на Kaggle (для README и отчёта)
KAGGLE_URL = "https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers"

# Корневая папка проекта и папка с данными (вычисляем от расположения модуля,
# чтобы код работал при запуске из любой рабочей папки)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Путь к локальной копии набора, которая хранится в репозитории
LOCAL_CSV = DATA_DIR / "BankChurners.csv"

# Время ожидания ответа сервера при загрузке по ссылке, в секундах
DOWNLOAD_TIMEOUT = 30

# Ограничение на размер загружаемого файла (защита от случайной загрузки
# гигантского файла), в байтах — 200 МБ
MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024

# Название целевого столбца исходного набора
TARGET_COLUMN = "Attrition_Flag"

# Все признаки клиента исходного набора (без идентификатора и целевого столбца)
FEATURE_COLUMNS = [
    "Customer_Age",
    "Gender",
    "Dependent_count",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
    "Months_on_book",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Avg_Open_To_Buy",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio",
]

# Русские названия признаков для графиков и сообщений об ошибках
FEATURE_NAMES_RU = {
    "Customer_Age": "Возраст клиента",
    "Gender": "Пол",
    "Dependent_count": "Число иждивенцев",
    "Education_Level": "Образование",
    "Marital_Status": "Семейное положение",
    "Income_Category": "Категория дохода",
    "Card_Category": "Категория карты",
    "Months_on_book": "Срок обслуживания, мес.",
    "Total_Relationship_Count": "Число продуктов банка",
    "Months_Inactive_12_mon": "Месяцев без активности за год",
    "Contacts_Count_12_mon": "Обращений в банк за год",
    "Credit_Limit": "Кредитный лимит",
    "Total_Revolving_Bal": "Возобновляемый остаток долга",
    "Avg_Open_To_Buy": "Доступный остаток лимита",
    "Total_Amt_Chng_Q4_Q1": "Изменение суммы операций Q4/Q1",
    "Total_Trans_Amt": "Сумма операций за год",
    "Total_Trans_Ct": "Число операций за год",
    "Total_Ct_Chng_Q4_Q1": "Изменение числа операций Q4/Q1",
    "Avg_Utilization_Ratio": "Средняя загрузка лимита",
    "Attrition_Flag": "Отток (1 — ушёл)",
}



# Русские подписи значений категориальных признаков. В файлах данных значения
# остаются такими, как в исходном наборе (на английском), а в интерфейсе,
# на графиках и в сообщениях об ошибках показываются русские подписи.
CATEGORY_LABELS_RU = {
    "F": "женский", "M": "мужской",
    "Uneducated": "без образования", "High School": "среднее", "College": "колледж",
    "Graduate": "высшее", "Post-Graduate": "магистратура", "Doctorate": "учёная степень",
    "Single": "холост / не замужем", "Married": "в браке", "Divorced": "в разводе",
    "Less than $40K": "менее $40 тыс.", "$40K - $60K": "$40–60 тыс.", "$60K - $80K": "$60–80 тыс.",
    "$80K - $120K": "$80–120 тыс.", "$120K +": "более $120 тыс.",
    "Blue": "синяя", "Silver": "серебряная", "Gold": "золотая", "Platinum": "платиновая",
    "Unknown": "нет сведений",
}


def category_label(value) -> str:
    """Русская подпись значения категории (или само значение, если перевода нет)."""
    return CATEGORY_LABELS_RU.get(str(value), str(value))


def field_name(column: str) -> str:
    """Возвращает понятное название поля: «Возраст клиента (Customer_Age)»."""
    russian = FEATURE_NAMES_RU.get(column)
    return f"{russian} ({column})" if russian else column


# Столбцы, без которых набор нельзя использовать для обучения
REQUIRED_TRAIN_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]


class DataLoadError(Exception):
    """Ошибка загрузки или проверки данных с сообщением для пользователя на русском."""


def _read_csv_bytes(content: bytes, source: str) -> pd.DataFrame:
    """
    Преобразует байты CSV-файла в таблицу pandas с проверкой на пустоту.

    :param content: содержимое файла
    :param source: описание источника для текста ошибки
    :return: таблица pandas
    """
    # Пустой файл (0 байт или только пробелы) сразу отклоняем
    if not content or not content.strip():
        raise DataLoadError(f"Файл «{source}» пустой: в нём нет ни одной строки.")
    try:
        # sep=None и engine="python" автоматически определяют разделитель
        df = pd.read_csv(io.BytesIO(content), sep=None, engine="python")
    except UnicodeDecodeError as exc:
        raise DataLoadError(
            f"Не удалось прочитать файл «{source}»: неизвестная кодировка. "
            "Сохраните файл в кодировке UTF-8."
        ) from exc
    except (pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error) as exc:
        raise DataLoadError(f"Файл «{source}» не похож на CSV-таблицу: {exc}") from exc
    # Таблица без строк данных (только заголовок) тоже считается пустой
    if df.empty:
        raise DataLoadError(f"В файле «{source}» есть заголовок, но нет строк с данными.")
    return df


def load_from_url(url: str = DATA_URL, timeout: int = DOWNLOAD_TIMEOUT) -> pd.DataFrame:
    """
    Загружает CSV-файл набора данных по прямой ссылке.

    :param url: адрес CSV-файла (http или https)
    :param timeout: время ожидания ответа сервера в секундах
    :return: таблица pandas с исходными данными
    :raises DataLoadError: при ошибке сети или неверном содержимом
    """
    # Проверяем, что пользователь указал именно веб-адрес
    url = (url or "").strip()
    if not url.lower().startswith(("http://", "https://")):
        raise DataLoadError("Ссылка должна начинаться с http:// или https://.")
    # Указываем заголовок User-Agent: некоторые серверы отклоняют запросы без него
    request = urllib.request.Request(url, headers={"User-Agent": "churn-service/1.0"})
    try:
        # Скачиваем содержимое файла с ограничением по размеру
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content = response.read(MAX_DOWNLOAD_BYTES + 1)
    except urllib.error.HTTPError as exc:
        # Сервер ответил, но с кодом ошибки (404 — нет файла, 403 — нет доступа)
        raise DataLoadError(
            f"Сервер вернул ошибку {exc.code} при загрузке по ссылке. Проверьте адрес."
        ) from exc
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as exc:
        # Нет сети, неверное имя сервера или истекло время ожидания
        raise DataLoadError(
            "Ссылка недоступна: нет подключения к сети или сервер не отвечает."
        ) from exc
    if len(content) > MAX_DOWNLOAD_BYTES:
        raise DataLoadError("Файл по ссылке слишком большой (более 200 МБ).")
    return _read_csv_bytes(content, url)


def load_user_csv(path) -> pd.DataFrame:
    """
    Загружает CSV-файл пользователя с диска (например, выгрузку клиентов).

    :param path: путь к файлу на диске
    :return: таблица pandas
    :raises DataLoadError: если файла нет, он пустой или не является CSV
    """
    if path is None or str(path).strip() == "":
        raise DataLoadError("Файл не выбран.")
    path = Path(path)
    if not path.exists():
        raise DataLoadError(f"Файл «{path.name}» не найден.")
    if path.is_dir():
        raise DataLoadError(f"«{path.name}» — это папка, а не файл.")
    # Читаем файл целиком в память и разбираем как CSV
    return _read_csv_bytes(path.read_bytes(), path.name)


def load_local(path=LOCAL_CSV) -> pd.DataFrame:
    """
    Читает локальную копию набора данных из папки data/.

    :param path: путь к CSV-файлу
    :return: таблица pandas с исходными данными
    """
    return load_user_csv(path)


def load_dataset(url: str = DATA_URL, local_path=LOCAL_CSV) -> tuple[pd.DataFrame, str]:
    """
    Загружает набор по ссылке, а при недоступной ссылке — из локального файла.

    :return: пара (таблица, описание источника)
    :raises DataLoadError: если недоступны оба источника
    """
    try:
        # Основной способ — прямая загрузка по ссылке
        return load_from_url(url), f"ссылка {url}"
    except DataLoadError as url_error:
        try:
            # Запасной способ — локальная копия в репозитории
            df = load_local(local_path)
        except DataLoadError as local_error:
            raise DataLoadError(
                f"Не удалось загрузить данные. По ссылке: {url_error} "
                f"Локальный файл: {local_error}"
            ) from local_error
        return df, f"локальный файл {Path(local_path).name} (ссылка недоступна: {url_error})"


def validate_columns(df: pd.DataFrame, required=None) -> None:
    """
    Проверяет, что в таблице есть все нужные столбцы.

    :param df: проверяемая таблица
    :param required: список обязательных столбцов (по умолчанию — для обучения)
    :raises DataLoadError: если каких-то столбцов не хватает
    """
    required = REQUIRED_TRAIN_COLUMNS if required is None else required
    missing = [col for col in required if col not in df.columns]
    if missing:
        # Показываем не больше 8 столбцов, чтобы сообщение оставалось читаемым
        shown = ", ".join(missing[:8]) + (" и др." if len(missing) > 8 else "")
        raise DataLoadError(
            f"В таблице нет нужных столбцов ({len(missing)} шт.): {shown}. "
            "Ожидается структура набора BankChurners."
        )


def save_dataset(df: pd.DataFrame, path) -> Path:
    """
    Сохраняет набор данных в CSV-файл в кодировке UTF-8.

    :param df: таблица для сохранения
    :param path: путь к файлу
    :return: путь к сохранённому файлу
    :raises DataLoadError: если таблица пустая или запись невозможна
    """
    if df is None or df.empty:
        raise DataLoadError("Нечего сохранять: набор данных пустой.")
    path = Path(path)
    try:
        # Создаём папку назначения, если её ещё нет
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8")
    except OSError as exc:
        raise DataLoadError(f"Не удалось сохранить файл «{path}»: {exc.strerror}.") from exc
    return path


# Столбцы, которые не несут информации для прогноза: идентификатор клиента
# и два столбца с результатами чужого наивного байесовского классификатора,
# которые авторы набора оставили по ошибке (в них «подсмотрен» ответ)
ID_COLUMN = "CLIENTNUM"
NAIVE_BAYES_PREFIX = "Naive_Bayes_Classifier_"


def drop_service_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Удаляет идентификатор клиента CLIENTNUM и оба столбца Naive_Bayes_Classifier_*.

    :param df: исходная таблица
    :return: новая таблица без служебных столбцов
    """
    # Собираем список столбцов для удаления (учитываем, что их может не быть)
    to_drop = [col for col in df.columns if col == ID_COLUMN or col.startswith(NAIVE_BAYES_PREFIX)]
    return df.drop(columns=to_drop)


# Соответствие значений целевого столбца числовым меткам:
# 1 — клиент ушёл (отток), 0 — клиент остался
TARGET_MAPPING = {"Attrited Customer": 1, "Existing Customer": 0}


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Переводит столбец Attrition_Flag в числа: «Attrited Customer» = 1, «Existing Customer» = 0.

    Если столбец уже числовой (0 и 1), он остаётся без изменений.

    :param df: таблица с целевым столбцом
    :return: новая таблица с числовой целевой меткой
    :raises DataLoadError: если в столбце встретились неизвестные значения
    """
    df = df.copy()
    column = df[TARGET_COLUMN]
    # Столбец уже закодирован — только проверяем, что там 0 и 1
    if pd.api.types.is_numeric_dtype(column):
        if not set(column.dropna().unique()) <= {0, 1}:
            raise DataLoadError("Целевой столбец Attrition_Flag должен содержать только 0 и 1.")
        df[TARGET_COLUMN] = column.astype(int)
        return df
    # Убираем случайные пробелы по краям и заменяем текст на числа
    mapped = column.astype(str).str.strip().map(TARGET_MAPPING)
    unknown = column[mapped.isna()].unique()
    if len(unknown) > 0:
        raise DataLoadError(
            "В столбце Attrition_Flag есть неизвестные значения: "
            + ", ".join(map(str, unknown[:5]))
        )
    df[TARGET_COLUMN] = mapped.astype(int)
    return df


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Полная очистка исходного набора: удаление служебных столбцов, проверка
    структуры и кодирование целевого признака.

    :param df: исходная таблица BankChurners
    :return: очищенная таблица, готовая к разбиению на выборки
    """
    df = drop_service_columns(df)
    validate_columns(df)
    df = encode_target(df)
    # Оставляем столбцы в фиксированном порядке: признаки, затем целевой
    return df[REQUIRED_TRAIN_COLUMNS].reset_index(drop=True)


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Отчёт о качестве данных по каждому столбцу: тип, число пропусков,
    число уникальных значений, число значений «Unknown», минимум и максимум.

    :param df: проверяемая таблица
    :return: таблица отчёта (одна строка на столбец)
    """
    rows = []
    for col in df.columns:
        series = df[col]
        numeric = pd.api.types.is_numeric_dtype(series)
        rows.append({
            "Столбец": col,
            "Название": FEATURE_NAMES_RU.get(col, "—"),
            "Тип": "число" if numeric else "категория",
            "Пропусков": int(series.isna().sum()),
            "Уникальных": int(series.nunique()),
            "Unknown": 0 if numeric else int((series.astype(str) == "Unknown").sum()),
            "Минимум": round(float(series.min()), 3) if numeric else "—",
            "Максимум": round(float(series.max()), 3) if numeric else "—",
        })
    report = pd.DataFrame(rows)
    # Отдельной строкой — число полных дубликатов строк
    duplicates = int(df.duplicated().sum())
    report.attrs["duplicates"] = duplicates
    return report
