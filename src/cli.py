# -*- coding: utf-8 -*-
"""
Командная строка сервиса прогнозирования оттока (без веб-интерфейса).

Примеры:
    python -m src.cli info model2.pt
    python -m src.cli predict model2.pt clients.csv -o прогноз.csv
    python -m src.cli evaluate model1.pt model2.pt model3.joblib
    python -m src.cli train mlp --epochs 40 -o my_model.pt
    python -m src.cli check
"""

import argparse
import sys
from pathlib import Path

from src import data, evaluation, models, pipeline, preprocessing, training


def command_info(args) -> int:
    """Печатает сведения о модели из файла."""
    print(models.load_model(args.model).describe())
    return 0


def command_predict(args) -> int:
    """Прогноз по CSV-файлу клиентов с сохранением результата."""
    loaded = models.load_model(args.model)
    clients = data.load_user_csv(args.clients)
    checked = preprocessing.validate_client_data(clients)
    features = preprocessing.transform_features(preprocessing.load_preprocessor(), checked)
    probabilities = loaded.predict_proba(features)
    # Решение принимается по точной вероятности, как в веб-интерфейсе;
    # округление до 4 знаков — только для вывода в файл
    clients["Вероятность ухода"] = probabilities.round(4)
    clients["Решение"] = ["уйдёт" if p >= loaded.threshold else "останется" for p in probabilities]
    output = Path(args.output or Path(args.clients).with_name(Path(args.clients).stem + "_прогноз.csv"))
    clients.to_csv(output, index=False, encoding="utf-8-sig")
    leaving = int((clients["Решение"] == "уйдёт").sum())
    print(f"Клиентов: {len(clients)}, прогноз «уйдёт»: {leaving}. Результат: {output}")
    return 0


def command_evaluate(args) -> int:
    """Метрики одной или нескольких моделей на тестовой выборке."""
    prepared = pipeline.load_prepared_data()
    entries = [(Path(path).name, models.load_model(path)) for path in args.models]
    table = evaluation.compare_models(entries, prepared["X_test"], prepared["y_test"])
    print(table.to_string(index=False))
    if args.output:
        evaluation.save_comparison(table, args.output)
        print(f"Таблица сохранена: {args.output}")
    return 0


def command_train(args) -> int:
    """Обучение модели на локальном наборе с сохранением в файл."""
    prepared = pipeline.load_prepared_data()
    log = print if args.verbose else (lambda message: None)
    if args.kind == "mlp":
        params = pipeline.model2_params() if args.improved else dict(pipeline.MODEL1_PARAMS)
        if args.epochs is not None:
            params["epochs"] = args.epochs
        if args.lr is not None:
            params["learning_rate"] = args.lr
        net, history, seconds = training.train_mlp(prepared, log=log, **params)
        threshold = 0.5
        if args.improved:
            valid = net.predict_proba(prepared["X_valid"]).numpy()
            threshold, _, _ = evaluation.find_best_threshold(prepared["y_valid"], valid)
        path = models.save_mlp(net, args.output or "model_cli.pt", threshold, "Нейросеть (командная строка)",
                               prepared["feature_names"], {"training_time_sec": seconds, **params})
    else:
        params = dict(pipeline.MODEL3_PARAMS)
        if args.epochs is not None:
            params["max_iter"] = args.epochs
        if args.lr is not None:
            params["learning_rate"] = args.lr
        booster, seconds = training.train_gradient_boosting(prepared, log=log, **params)
        path = models.save_sklearn_model(booster, args.output or "model_cli.joblib", 0.5,
                                         "Градиентный бустинг (командная строка)", prepared["feature_names"],
                                         {"training_time_sec": seconds, **params})
    loaded = models.load_model(path)
    metrics = evaluation.compute_metrics(prepared["y_test"], loaded.predict_proba(prepared["X_test"]),
                                         loaded.threshold)
    print(f"Модель сохранена: {path}. Время обучения: {seconds:.1f} с")
    print("Тест: " + ", ".join(f"{evaluation.METRIC_NAMES_RU[k]} = {evaluation.format_metric(v)}" for k, v in metrics.items()))
    return 0


def command_check(args) -> int:
    """Проверка воспроизводимости: переобучение и сравнение с моделями из файлов."""
    table, ok = pipeline.check_reproducibility()
    print(table.to_string(index=False))
    print("Метрики совпадают с сохранёнными моделями." if ok else "Есть расхождения метрик.")
    return 0 if ok else 1


# Допустимые значения параметров обучения (те же, что в веб-интерфейсе)
MAX_EPOCHS = 500
MIN_LEARNING_RATE = 1e-5
MAX_LEARNING_RATE = 1.0


def epochs_type(text: str) -> int:
    """Число эпох: целое от 1 до MAX_EPOCHS, иначе понятная ошибка argparse."""
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"число эпох должно быть целым числом, указано «{text}»") from exc
    if not 1 <= value <= MAX_EPOCHS:
        raise argparse.ArgumentTypeError(f"число эпох должно быть от 1 до {MAX_EPOCHS}, указано {value}")
    return value


def learning_rate_type(text: str) -> float:
    """Скорость обучения: конечное число от MIN_LEARNING_RATE до MAX_LEARNING_RATE."""
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"скорость обучения должна быть числом, указано «{text}»") from exc
    if not MIN_LEARNING_RATE <= value <= MAX_LEARNING_RATE:
        raise argparse.ArgumentTypeError(
            f"скорость обучения должна быть от {MIN_LEARNING_RATE:g} до {MAX_LEARNING_RATE:g}, указано {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Создаёт разбор аргументов командной строки с русскими подсказками."""
    parser = argparse.ArgumentParser(prog="python -m src.cli",
                                     description="Сервис прогнозирования оттока держателей кредитных карт")
    sub = parser.add_subparsers(dest="command", required=True, title="команды")
    info = sub.add_parser("info", help="сведения о модели")
    info.add_argument("model", help="файл модели .pt или .joblib")
    info.set_defaults(func=command_info)
    predict = sub.add_parser("predict", help="прогноз по CSV-файлу клиентов")
    predict.add_argument("model", help="файл модели")
    predict.add_argument("clients", help="CSV-файл со списком клиентов")
    predict.add_argument("-o", "--output", help="файл результата (по умолчанию <имя>_прогноз.csv)")
    predict.set_defaults(func=command_predict)
    evaluate = sub.add_parser("evaluate", help="метрики моделей на тестовой выборке")
    evaluate.add_argument("models", nargs="+", help="файлы моделей")
    evaluate.add_argument("-o", "--output", help="сохранить таблицу в CSV")
    evaluate.set_defaults(func=command_evaluate)
    train = sub.add_parser("train", help="обучить модель и сохранить в файл")
    train.add_argument("kind", choices=["mlp", "gb"], help="mlp — нейросеть, gb — градиентный бустинг")
    train.add_argument("--improved", action="store_true", help="параметры улучшенной нейросети (как model2.pt)")
    train.add_argument("--epochs", type=epochs_type, help="число эпох (для бустинга — деревьев)")
    train.add_argument("--lr", type=learning_rate_type, help="скорость обучения")
    train.add_argument("-o", "--output", help="файл для сохранения модели")
    train.add_argument("-v", "--verbose", action="store_true", help="выводить ход обучения по эпохам")
    train.set_defaults(func=command_train)
    check = sub.add_parser("check", help="проверить воспроизводимость метрик моделей")
    check.set_defaults(func=command_check)
    return parser


def main(argv=None) -> int:
    """Разбирает аргументы и выполняет команду; ошибки выводит по-русски без трассировки."""
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (data.DataLoadError, models.ModelLoadError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
