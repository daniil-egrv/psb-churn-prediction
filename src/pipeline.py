# -*- coding: utf-8 -*-
"""
Сквозной сценарий обучения и проверки воспроизводимости моделей.

Повторяет обучение всех трёх моделей с теми же параметрами и random_state,
что в research.ipynb, и сравнивает метрики с моделями, сохранёнными в файлах.
Запуск из командной строки: python -m src.pipeline
"""

import sys

import numpy as np

from src import data, evaluation, models, preprocessing, training

# Параметры моделей — те же, что в research.ipynb (MODEL2_PARAMS — значение по
# умолчанию, фактические параметры model2.pt читаются из файла модели)
MODEL1_PARAMS = dict(epochs=40, learning_rate=1e-3, hidden_sizes=(64, 32))
MODEL2_PARAMS = dict(epochs=150, learning_rate=1e-3, hidden_sizes=(128, 64), dropout=0.3,
                     batch_norm=True, pos_weight="sqrt", early_stopping_patience=20,
                     monitor="valid_f1")
MODEL3_PARAMS = dict(max_iter=300, learning_rate=0.1)

# Файлы сохранённых моделей
MODEL_FILES = {
    "model1.pt": data.PROJECT_ROOT / "model1.pt",
    "model2.pt": data.PROJECT_ROOT / "model2.pt",
    "model3.joblib": data.PROJECT_ROOT / "model3.joblib",
}


def model2_params() -> dict:
    """Параметры обучения улучшенной нейросети, сохранённые в model2.pt."""
    extra = models.load_model(MODEL_FILES["model2.pt"]).info.get("extra", {})
    keys = ("epochs", "learning_rate", "hidden_sizes", "dropout", "batch_norm", "pos_weight",
            "early_stopping_patience", "monitor")
    params = {key: extra[key] for key in keys if key in extra}
    if "hidden_sizes" in params:
        params["hidden_sizes"] = tuple(params["hidden_sizes"])
    return params or dict(MODEL2_PARAMS)


def load_prepared_data() -> dict:
    """Загружает локальный набор, очищает его и готовит выборки по сохранённым индексам."""
    df = data.prepare_dataset(data.load_local())
    split = preprocessing.load_split_indices()
    return preprocessing.prepare_data(df, split=split)


def retrain_all(prepared: dict, log=print) -> dict:
    """
    Заново обучает три модели с фиксированными параметрами.

    :return: словарь {имя файла: (вероятности на тесте, порог)}
    """
    quiet = lambda message: None  # noqa: E731 — подавляем вывод по эпохам
    results = {}
    model1, _, _ = training.train_mlp(prepared, log=quiet, **MODEL1_PARAMS)
    results["model1.pt"] = (model1.predict_proba(prepared["X_test"]).numpy(), 0.5)
    log("model1.pt переобучена")
    # Параметры улучшенной нейросети берутся из файла model2.pt: конфигурация
    # выбирается в research.ipynb на том компьютере, где обучалась модель
    model2, _, _ = training.train_mlp(prepared, log=quiet, **model2_params())
    valid_proba = model2.predict_proba(prepared["X_valid"]).numpy()
    threshold2, _, _ = evaluation.find_best_threshold(prepared["y_valid"], valid_proba)
    results["model2.pt"] = (model2.predict_proba(prepared["X_test"]).numpy(), threshold2)
    log("model2.pt переобучена")
    model3, _ = training.train_gradient_boosting(prepared, log=quiet, **MODEL3_PARAMS)
    results["model3.joblib"] = (model3.predict_proba(prepared["X_test"])[:, 1], 0.5)
    log("model3.joblib переобучена")
    return results


def check_reproducibility(prepared: dict | None = None, tolerance: float = 1e-4, log=print):
    """
    Сравнивает метрики заново обученных моделей с метриками моделей из файлов.

    :param tolerance: допустимое расхождение метрик
    :return: (таблица сравнения, признак полного совпадения)
    """
    import pandas as pd

    prepared = prepared or load_prepared_data()
    retrained = retrain_all(prepared, log=log)
    rows, all_match = [], True
    for file_name, (proba_new, threshold_new) in retrained.items():
        saved = models.load_model(MODEL_FILES[file_name])
        saved_metrics = evaluation.compute_metrics(
            prepared["y_test"], saved.predict_proba(prepared["X_test"]), saved.threshold)
        new_metrics = evaluation.compute_metrics(prepared["y_test"], proba_new, threshold_new)
        for metric in ("accuracy", "f1", "recall", "precision", "roc_auc"):
            match = abs(saved_metrics[metric] - new_metrics[metric]) <= tolerance
            all_match &= bool(match)
            rows.append({"Модель": file_name, "Метрика": evaluation.METRIC_NAMES_RU[metric],
                         "Из файла": round(saved_metrics[metric], 4),
                         "После переобучения": round(new_metrics[metric], 4),
                         "Совпадает": "да" if match else "нет"})
        all_match &= bool(np.isclose(saved.threshold, threshold_new))
    return pd.DataFrame(rows), all_match


def main() -> int:
    """Проверка воспроизводимости из командной строки: код 0 — совпадают, 1 — есть расхождения."""
    table, ok = check_reproducibility()
    print(table.to_string(index=False))
    print("Метрики совпадают с сохранёнными моделями." if ok else "ВНИМАНИЕ: есть расхождения метрик.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
