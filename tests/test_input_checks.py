# -*- coding: utf-8 -*-
"""
Тесты проверки входных данных и исправлений по замечаниям к коду
(БР-06 … БР-13 в tests/bug_reports.md).
"""

import numpy as np
import pandas as pd
import pytest

from src import cli
from src import data
from src import evaluation as ev
from src import interface as ui
from src import preprocessing as prep
from src.data import PROJECT_ROOT


def form_values(**changes):
    """Значения полей формы прогноза: клиент по умолчанию с заменой отдельных полей."""
    client = dict(ui.DEFAULT_CLIENT)
    client.update(changes)
    return [client[col] for col in prep.MODEL_FEATURES]


@pytest.fixture()
def model_state():
    """Состояние приложения с загруженной улучшенной нейросетью."""
    state = ui.AppState()
    ui.on_load_builtin("model2.pt — улучшенная нейросеть", state)
    return state


# --- БР-06: бесконечность в числовом поле --------------------------------


@pytest.mark.parametrize("value", [np.inf, -np.inf, "inf", "-Infinity"])
def test_infinity_in_form(model_state, value):
    """Значение inf в форме не роняет прогноз, а даёт сообщение об ошибке."""
    probabilities, text = ui.on_predict_one(model_state, *form_values(Credit_Limit=value))
    assert probabilities is None
    assert "конечное число" in text and "Кредитный лимит" in text


def test_infinity_in_csv(model_state, tmp_path, raw_df):
    """Значение inf в CSV-файле клиентов: понятная ошибка в интерфейсе."""
    path = tmp_path / "clients_inf.csv"
    clients = raw_df.head(5).copy()
    clients["Total_Trans_Amt"] = clients["Total_Trans_Amt"].astype(float)
    clients.loc[2, "Total_Trans_Amt"] = np.inf
    clients.to_csv(path, index=False)
    with pytest.raises(ui.gr.Error, match="конечное число"):
        ui.on_predict_csv(str(path), model_state)


def test_infinity_in_cli(tmp_path, raw_df, capsys):
    """Значение inf в CSV-файле клиентов: командная строка возвращает код 2 без трассировки."""
    path = tmp_path / "clients_inf.csv"
    clients = raw_df.head(5).copy()
    clients.loc[0, "Credit_Limit"] = np.inf
    clients.to_csv(path, index=False)
    assert cli.main(["predict", str(PROJECT_ROOT / "model2.pt"), str(path)]) == 2
    assert "конечное число" in capsys.readouterr().err


# --- БР-07: допустимые диапазоны ------------------------------------------


@pytest.mark.parametrize("column, value", [
    ("Customer_Age", -30), ("Customer_Age", 1e9), ("Customer_Age", 17), ("Customer_Age", 101),
    ("Credit_Limit", -1), ("Total_Trans_Amt", -100), ("Total_Trans_Ct", -1),
    ("Months_Inactive_12_mon", 13), ("Avg_Utilization_Ratio", 1.5), ("Avg_Utilization_Ratio", -0.1),
])
def test_out_of_range_rejected(clean_df, column, value):
    """Значения вне допустимого диапазона отклоняются с сообщением на русском."""
    client = clean_df[prep.MODEL_FEATURES].head(1).copy()
    client[column] = value
    with pytest.raises(data.DataLoadError, match="вне допустимого диапазона"):
        prep.validate_client_data(client)


@pytest.mark.parametrize("column, value", [
    ("Customer_Age", 18), ("Customer_Age", 100), ("Credit_Limit", 0),
    ("Avg_Utilization_Ratio", 0), ("Avg_Utilization_Ratio", 1), ("Months_Inactive_12_mon", 12),
])
def test_range_boundaries_accepted(clean_df, column, value):
    """Граничные значения диапазонов допустимы."""
    client = clean_df[prep.MODEL_FEATURES].head(1).copy()
    client[column] = value
    assert prep.validate_client_data(client)[column].iloc[0] == value


def test_negative_age_in_form(model_state):
    """Возраст −30 в форме: прогноз не выполняется."""
    probabilities, text = ui.on_predict_one(model_state, *form_values(Customer_Age=-30))
    assert probabilities is None and "от 18 до 100" in text


def test_all_reference_data_in_range(clean_df):
    """Все клиенты исходного набора проходят проверку диапазонов."""
    assert len(prep.validate_client_data(clean_df)) == len(clean_df)


# --- БР-08: некорректный набор на вкладке «Данные» -------------------------


def upload(state, frame, tmp_path, name="data.csv"):
    """Загружает таблицу как CSV-файл через кнопку вкладки «Данные»."""
    path = tmp_path / name
    frame.to_csv(path, index=False)
    return ui.on_upload_csv(str(path), state)


@pytest.mark.parametrize("rows", [5, 20])
def test_small_dataset_rejected(tmp_path, raw_df, rows):
    """Набор из нескольких строк: сообщение об ошибке, прежний набор сохраняется."""
    state = ui.AppState()
    ui.on_load_local(state)
    churned = raw_df[raw_df["Attrition_Flag"] == "Attrited Customer"].head(2)
    small = pd.concat([churned, raw_df.head(rows - 2)])
    state, summary, _ = upload(state, small, tmp_path)
    assert summary.startswith("**Ошибка:**") and "не меньше 50 строк" in summary
    # Состояние не изменилось: остался ранее загруженный полный набор
    assert len(state.clean_df) == len(raw_df) and "локальный файл" in state.source


def test_dataset_with_one_class_rejected(tmp_path, raw_df):
    """Набор без ушедших клиентов нельзя разбить на выборки для обучения."""
    state = ui.AppState()
    stayed = raw_df[raw_df["Attrition_Flag"] == "Existing Customer"].head(200)
    state, summary, _ = upload(state, stayed, tmp_path)
    assert "ушедших клиентов" in summary and state.clean_df is None


def test_unknown_category_in_dataset(tmp_path, raw_df):
    """Card_Category = Diamond в загружаемом наборе: сообщение со списком допустимых значений."""
    state = ui.AppState()
    frame = raw_df.copy()
    frame.loc[0, "Card_Category"] = "Diamond"
    state, summary, _ = upload(state, frame, tmp_path)
    assert "Diamond" in summary and "Platinum" in summary and state.clean_df is None


def test_infinity_in_dataset(tmp_path, raw_df):
    """Значение inf в загружаемом наборе: сообщение об ошибке, а не сбой."""
    state = ui.AppState()
    frame = raw_df.copy()
    frame.loc[3, "Credit_Limit"] = np.inf
    state, summary, _ = upload(state, frame, tmp_path)
    assert "конечное число" in summary and state.prepared is None


# --- БР-09: сравнение моделей на тесте сохранённого разбиения ---------------


def test_other_dataset_gets_new_split(tmp_path, raw_df):
    """Для набора, отличного от BankChurners, сохранённое разбиение не используется."""
    state = ui.AppState()
    state, summary, _ = upload(state, raw_df.head(300), tmp_path)
    assert "новое разбиение" in summary
    assert sum(len(v) for v in state.prepared["split"].values()) == 300


def test_same_size_other_dataset_gets_new_split(tmp_path, raw_df):
    """Набор того же размера, но с другими строками, тоже получает новое разбиение."""
    state = ui.AppState()
    shuffled = raw_df.sample(frac=1, random_state=1)
    state, summary, _ = upload(state, shuffled, tmp_path)
    assert "новое разбиение" in summary


def test_comparison_always_on_saved_test(tmp_path, monkeypatch, raw_df):
    """После загрузки первых 300 строк сравнение всё равно идёт на тесте из split_indices.json."""
    monkeypatch.setattr(ui, "OUTPUT_DIR", tmp_path / "outputs")
    state = ui.AppState()
    upload(state, raw_df.head(300), tmp_path)
    table, _, _, summary, _, lift, _ = ui.on_compare(["model1.pt — первичная нейросеть"], None, False, state)
    saved_test = prep.load_split_indices()["test"]
    assert lift["Клиентов"].sum() == len(saved_test)
    assert "split_indices.json" in summary and "BankChurners" in summary


# --- БР-10: ROC-AUC при одном классе ------------------------------------------


def test_roc_auc_undefined_for_one_class():
    """При одном классе ROC-AUC не определена (NaN), а не 0.5."""
    metrics = ev.compute_metrics([0, 0, 0, 0], [0.1, 0.2, 0.3, 0.9])
    assert np.isnan(metrics["roc_auc"])
    assert ev.format_metric(metrics["roc_auc"]) == "не определена"


def test_roc_auc_always_computed():
    """При двух классах ROC-AUC считается через roc_auc_score, в том числе для одинаковых вероятностей."""
    assert ev.compute_metrics([0, 1, 1, 0], [0.4, 0.4, 0.4, 0.4])["roc_auc"] == 0.5
    assert ev.compute_metrics([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])["roc_auc"] == 0.0
    assert ev.format_metric(0.97123) == "0.9712"


# --- БР-11: командная строка ------------------------------------------------


def test_cli_threshold_uses_exact_probability(tmp_path, clients_csv, monkeypatch):
    """Решение принимается по точной вероятности: 0.60996 при пороге 0.61 — «останется»."""
    loaded = cli.models.load_model(PROJECT_ROOT / "model2.pt")
    loaded.threshold = 0.61
    monkeypatch.setattr(loaded, "predict_proba", lambda x: np.full(len(x), 0.60996))
    monkeypatch.setattr(cli.models, "load_model", lambda path: loaded)
    output = tmp_path / "out.csv"
    assert cli.main(["predict", "model2.pt", str(clients_csv), "-o", str(output)]) == 0
    result = pd.read_csv(output)
    assert (result["Вероятность ухода"] == 0.61).all()
    assert (result["Решение"] == "останется").all()


@pytest.mark.parametrize("args", [
    ["--epochs", "0"], ["--epochs", "-5"], ["--epochs", "abc"], ["--epochs", "100000"],
    ["--lr", "0"], ["--lr", "-0.1"], ["--lr", "inf"], ["--lr", "nan"],
])
def test_cli_bad_training_params(args, capsys):
    """Недопустимые --epochs и --lr отклоняются с кодом 2 до начала обучения."""
    with pytest.raises(SystemExit) as error:
        cli.main(["train", "gb", *args])
    assert error.value.code == 2
    assert "должн" in capsys.readouterr().err
