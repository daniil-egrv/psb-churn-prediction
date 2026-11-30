# -*- coding: utf-8 -*-
"""
Негативные тесты: сервис должен отклонять некорректный ввод понятным
сообщением на русском, а не аварийно завершаться.
"""

import gradio as gr
import pytest

from src import data, models
from src import preprocessing as prep
from src.interface import check_training_params


def test_empty_file(tmp_path):
    """Пустой файл → сообщение «пустой»."""
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(data.DataLoadError, match="пустой"):
        data.load_user_csv(path)


def test_header_only_file(tmp_path):
    """Файл только с заголовком → сообщение «нет строк с данными»."""
    path = tmp_path / "header.csv"
    path.write_text("a,b,c\n", encoding="utf-8")
    with pytest.raises(data.DataLoadError, match="нет строк"):
        data.load_user_csv(path)


def test_missing_file():
    """Несуществующий файл → сообщение «не найден»."""
    with pytest.raises(data.DataLoadError, match="не найден"):
        data.load_user_csv("нет_такого_файла.csv")


def test_file_without_required_columns(tmp_path):
    """Таблица без нужных столбцов → перечень отсутствующих столбцов."""
    path = tmp_path / "wrong.csv"
    path.write_text("x,y\n1,2\n3,4\n", encoding="utf-8")
    df = data.load_user_csv(path)
    with pytest.raises(data.DataLoadError, match="нет нужных столбцов"):
        data.prepare_dataset(df)


def test_binary_garbage_file(tmp_path):
    """Двоичный файл вместо CSV → понятная ошибка, а не исключение pandas."""
    path = tmp_path / "garbage.csv"
    path.write_bytes(bytes(range(256)) * 20)
    with pytest.raises(data.DataLoadError):
        df = data.load_user_csv(path)
        data.prepare_dataset(df)


def test_unknown_target_values(raw_df):
    """Неизвестное значение в Attrition_Flag → сообщение с этим значением."""
    df = raw_df.head(5).copy()
    df.loc[0, "Attrition_Flag"] = "Maybe"
    with pytest.raises(data.DataLoadError, match="Maybe"):
        data.encode_target(df)


def test_text_in_numeric_field(clean_df):
    """Текст в числовом поле → сообщение «должно быть число»."""
    client = clean_df[prep.MODEL_FEATURES].head(2).astype(object)
    client.loc[client.index[1], "Credit_Limit"] = "много"
    with pytest.raises(data.DataLoadError, match="должно быть число"):
        prep.validate_client_data(client)


def test_unknown_category(clean_df):
    """Неизвестная категория → перечень допустимых значений."""
    client = clean_df[prep.MODEL_FEATURES].head(1).copy()
    client.loc[client.index[0], "Card_Category"] = "Diamond"
    with pytest.raises(data.DataLoadError, match="Допустимые значения"):
        prep.validate_client_data(client)


def test_corrupted_model_file(tmp_path):
    """Повреждённый файл модели → сообщение «повреждён»."""
    for name in ("broken.pt", "broken.joblib"):
        path = tmp_path / name
        path.write_bytes(b"\x00\x01 not a model")
        with pytest.raises(models.ModelLoadError, match="повреждён"):
            models.load_model(path)


def test_unsupported_model_extension(tmp_path):
    """Файл модели с неверным расширением → сообщение «Неподдерживаемый формат»."""
    path = tmp_path / "model.txt"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(models.ModelLoadError, match="Неподдерживаемый формат"):
        models.load_model(path)


def test_unavailable_url():
    """Недоступная ссылка → сообщение «Ссылка недоступна» (порт 9 закрыт)."""
    with pytest.raises(data.DataLoadError, match="недоступна"):
        data.load_from_url("http://127.0.0.1:9/BankChurners.csv", timeout=3)


def test_not_a_url():
    """Текст вместо ссылки → сообщение о формате адреса."""
    with pytest.raises(data.DataLoadError, match="http"):
        data.load_from_url("BankChurners.csv")


@pytest.mark.parametrize("epochs, rate", [(0, 0.001), (1000, 0.001), (10, 0), (10, 5), ("abc", 0.1)])
def test_bad_training_params(epochs, rate):
    """Недопустимые число эпох и скорость обучения отклоняются."""
    with pytest.raises(gr.Error):
        check_training_params(epochs, rate)


def test_prediction_error_clears_previous_result():
    """БР-03: при ошибке ввода прогноз очищается, показывается только сообщение об ошибке."""
    from src import interface as ui

    state = ui.AppState()
    ui.on_load_builtin("model2.pt — улучшенная нейросеть", state)
    values = [ui.DEFAULT_CLIENT[col] for col in prep.MODEL_FEATURES]
    values[prep.MODEL_FEATURES.index("Customer_Age")] = "сорок"
    probabilities, text = ui.on_predict_one(state, *values)
    assert probabilities is None
    assert "Прогноз не выполнен" in text and "Вероятность ухода" not in text


def test_error_message_uses_russian_field_name(clean_df):
    """БР-02: в сообщении об ошибке ввода указано русское название поля."""
    client = clean_df[prep.MODEL_FEATURES].head(1).astype(object)
    client.loc[client.index[0], "Customer_Age"] = "сорок"
    with pytest.raises(data.DataLoadError, match="Возраст клиента"):
        prep.validate_client_data(client)


def test_errors_have_russian_title():
    """БР-01: всплывающие ошибки интерфейса имеют русский заголовок."""
    from src import interface as ui

    assert ui.fail("проверка").title == "Ошибка"
