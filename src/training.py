# -*- coding: utf-8 -*-
"""
Модуль обучения моделей прогнозирования оттока.

Содержит цикл обучения нейросети MLP по эпохам: после каждой эпохи
считаются потери и F1 на обучающей и проверочной выборках, замеряется время.
"""

import copy
import random
import time

import numpy as np
import torch
from torch import nn

from src.evaluation import DEFAULT_THRESHOLD, compute_metrics
from src.models import DEFAULT_HIDDEN_SIZES, ChurnMLP
from src.preprocessing import BATCH_SIZE, RANDOM_STATE, make_dataloader

# Параметры обучения первичной нейросети по умолчанию
DEFAULT_EPOCHS = 30
DEFAULT_LEARNING_RATE = 1e-3


def set_seed(seed: int = RANDOM_STATE) -> None:
    """
    Фиксирует зёрна всех генераторов случайных чисел (Python, NumPy, PyTorch),
    чтобы повторное обучение давало те же веса и метрики.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Детерминированные алгоритмы PyTorch: при недетерминированной операции
    # будет ошибка, а не тихое расхождение результатов
    torch.use_deterministic_algorithms(True)
    # Один поток вычислений: при нескольких потоках порядок сложения частичных
    # сумм может меняться от запуска к запуску, и веса сети немного расходятся.
    # Сеть небольшая, поэтому обучение почти не замедляется.
    torch.set_num_threads(1)


def train_one_epoch(model, loader, loss_fn, optimizer) -> float:
    """
    Одна эпоха обучения: проход по всем пакетам обучающей выборки.

    Для каждого пакета: прямой проход → значение функции потерь →
    обратное распространение ошибки → шаг оптимизатора Adam.

    :return: средняя потеря за эпоху
    """
    model.train()
    total_loss, total_count = 0.0, 0
    for features, labels in loader:
        optimizer.zero_grad()              # обнуляем градиенты прошлого шага
        logits = model(features)           # прямой проход
        loss = loss_fn(logits, labels)     # функция потерь BCE
        loss.backward()                    # обратное распространение ошибки
        optimizer.step()                   # обновление весов
        total_loss += loss.item() * len(labels)
        total_count += len(labels)
    return total_loss / total_count


@torch.no_grad()
def evaluate_epoch(model, x: np.ndarray, y: np.ndarray, loss_fn,
                   threshold: float = DEFAULT_THRESHOLD) -> tuple[float, float]:
    """
    Считает потери и F1 по классу «ушёл» на всей выборке после эпохи.

    :return: (потери, F1)
    """
    model.eval()
    features = torch.as_tensor(x, dtype=torch.float32)
    labels = torch.as_tensor(y, dtype=torch.float32).reshape(-1, 1)
    logits = model(features)
    loss = loss_fn(logits, labels).item()
    probabilities = torch.sigmoid(logits).squeeze(1).numpy()
    f1 = compute_metrics(y, probabilities, threshold)["f1"]
    return loss, f1


def compute_pos_weight(y: np.ndarray) -> float:
    """
    Вычисляет вес класса «ушёл» для функции потерь: отношение числа оставшихся
    клиентов к числу ушедших (для BankChurners ≈ 5,2).

    Взвешенная BCE: L = −[w · y · ln σ(z) + (1 − y) · ln(1 − σ(z))],
    где w — вес положительного класса (pos_weight).
    """
    positives = float(np.sum(y == 1))
    negatives = float(np.sum(y == 0))
    if positives == 0:
        return 1.0
    return negatives / positives


def train_mlp(prepared: dict, epochs: int = DEFAULT_EPOCHS,
              learning_rate: float = DEFAULT_LEARNING_RATE,
              hidden_sizes=DEFAULT_HIDDEN_SIZES, seed: int = RANDOM_STATE,
              batch_size: int = BATCH_SIZE, pos_weight: float | None = None,
              dropout: float = 0.0, batch_norm: bool = False,
              early_stopping_patience: int | None = None, monitor: str = "valid_loss",
              log=print):
    """
    Обучает нейросеть MLP по эпохам.

    :param prepared: результат preprocessing.prepare_data
    :param epochs: число эпох
    :param learning_rate: скорость обучения оптимизатора Adam
    :param hidden_sizes: размеры скрытых слоёв
    :param seed: зерно генератора случайных чисел
    :param pos_weight: вес класса «ушёл» в функции потерь (None — без веса,
        "auto" — отношение классов по обучающей выборке, "sqrt" — корень из него)
    :param dropout: доля отключаемых нейронов в слоях Dropout (0 — без Dropout)
    :param batch_norm: добавлять ли BatchNorm после линейных слоёв
    :param early_stopping_patience: через сколько эпох без улучшения остановить
        обучение (None — без ранней остановки)
    :param monitor: метрика ранней остановки: "valid_loss" (меньше — лучше)
        или "valid_f1" (больше — лучше)
    :param log: функция вывода сообщений о ходе обучения
    :return: (модель, история по эпохам, время обучения в секундах);
        в истории также записаны лучшая эпоха (best_epoch) и признак ранней остановки
    """
    set_seed(seed)
    model = ChurnMLP(prepared["X_train"].shape[1], hidden_sizes,
                     dropout=dropout, batch_norm=batch_norm)
    # Неполный последний пакет отбрасывается (drop_last): пакет из одного клиента
    # ломает BatchNorm. Если вся выборка меньше пакета, она идёт одним пакетом.
    loader = make_dataloader(prepared["X_train"], prepared["y_train"],
                             batch_size=batch_size, shuffle=True, seed=seed,
                             drop_last=len(prepared["X_train"]) > batch_size)
    # BCEWithLogitsLoss = сигмоида + бинарная кросс-энтропия (BCE) в одной функции;
    # pos_weight усиливает штраф за ошибки на ушедших клиентах
    if pos_weight == "auto":
        pos_weight = compute_pos_weight(prepared["y_train"])
    elif pos_weight == "sqrt":
        # Смягчённый вес: квадратный корень из отношения классов (≈ 2,3)
        pos_weight = compute_pos_weight(prepared["y_train"]) ** 0.5
    weight_tensor = None if pos_weight is None else torch.tensor([float(pos_weight)])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = {"epoch": [], "train_loss": [], "valid_loss": [],
               "train_f1": [], "valid_f1": [], "epoch_time": []}
    # Состояние ранней остановки: лучшее значение метрики, эпоха и копия весов
    lower_is_better = monitor.endswith("loss")
    best_value = float("inf") if lower_is_better else float("-inf")
    best_epoch, best_state, stale_epochs = 0, None, 0
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        train_one_epoch(model, loader, loss_fn, optimizer)
        # После эпохи оцениваем модель на всей обучающей и проверочной выборках
        train_loss, train_f1 = evaluate_epoch(model, prepared["X_train"], prepared["y_train"], loss_fn)
        valid_loss, valid_f1 = evaluate_epoch(model, prepared["X_valid"], prepared["y_valid"], loss_fn)
        for key, value in (("epoch", epoch), ("train_loss", train_loss), ("valid_loss", valid_loss),
                           ("train_f1", train_f1), ("valid_f1", valid_f1),
                           ("epoch_time", time.perf_counter() - epoch_start)):
            history[key].append(value)
        log(f"Эпоха {epoch:3d}/{epochs}: потери {train_loss:.4f} / {valid_loss:.4f}, "
            f"F1 {train_f1:.4f} / {valid_f1:.4f} (обучение / проверка)")
        # Запоминаем веса, если метрика на проверочной выборке улучшилась
        current = history[monitor][-1]
        improved = current < best_value if lower_is_better else current > best_value
        if improved:
            best_value, best_epoch, stale_epochs = current, epoch, 0
            # Без копии содержимое сохранённых тензоров менялось бы вместе
            # с весами сети. Тогда вернуться к лучшей эпохе уже не получится.
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale_epochs += 1
        if early_stopping_patience is not None and stale_epochs >= early_stopping_patience:
            log(f"Ранняя остановка на эпохе {epoch}: {early_stopping_patience} эпох без улучшения "
                f"{monitor}, возвращаем веса эпохи {best_epoch}")
            break
    training_time = time.perf_counter() - start
    # При ранней остановке возвращаем лучшие веса, иначе оставляем веса последней эпохи
    if early_stopping_patience is not None and best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = history["epoch"][-1]
    history["best_epoch"] = best_epoch
    history["stopped_early"] = len(history["epoch"]) < epochs
    model.eval()
    return model, history, training_time


def train_gradient_boosting(prepared: dict, seed: int = RANDOM_STATE,
                            max_iter: int = 300, learning_rate: float = 0.1, log=print):
    """
    Обучает модель сравнения HistGradientBoostingClassifier на той же
    обучающей выборке, что и нейросеть.

    :return: (модель, время обучения в секундах)
    """
    from src.models import build_gradient_boosting

    model = build_gradient_boosting(random_state=seed, max_iter=max_iter, learning_rate=learning_rate)
    start = time.perf_counter()
    model.fit(prepared["X_train"], prepared["y_train"].astype(int))
    training_time = time.perf_counter() - start
    log(f"Градиентный бустинг обучен за {training_time:.1f} с ({max_iter} деревьев)")
    return model, training_time


def gradient_boosting_history(model, prepared: dict, step: int = 1) -> dict:
    """
    Строит историю обучения градиентного бустинга по итерациям (числу деревьев):
    логистические потери и F1 на обучающей и проверочной выборках.

    Использует staged_predict_proba — прогнозы после добавления каждого дерева.
    Формат совпадает с историей нейросети, поэтому подходят те же графики.
    """
    from sklearn.metrics import log_loss

    history = {"epoch": [], "train_loss": [], "valid_loss": [], "train_f1": [], "valid_f1": []}
    stages = {}
    for name in ("train", "valid"):
        x, y = prepared[f"X_{name}"], prepared[f"y_{name}"]
        for i, proba in enumerate(model.staged_predict_proba(x), start=1):
            if i % step == 0:
                stages.setdefault(i, {})[name] = (
                    log_loss(y, proba[:, 1], labels=[0, 1]),
                    compute_metrics(y, proba[:, 1])["f1"],
                )
    for iteration in sorted(stages):
        history["epoch"].append(iteration)
        history["train_loss"].append(stages[iteration]["train"][0])
        history["valid_loss"].append(stages[iteration]["valid"][0])
        history["train_f1"].append(stages[iteration]["train"][1])
        history["valid_f1"].append(stages[iteration]["valid"][1])
    return history


# Варианты улучшенной нейросети для выбора (все с BatchNorm, ранней остановкой
# по F1 на проверке и подбором порога). Выбор делается по среднему F1 на
# проверочной выборке за несколько запусков с разными random_state, потому что
# результат одной нейросети заметно зависит от начальных весов.
MODEL2_CANDIDATES = {
    "64-32, без Dropout и веса класса": dict(hidden_sizes=(64, 32)),
    "128-64, Dropout 0,3, вес класса 5,2": dict(hidden_sizes=(128, 64), dropout=0.3, pos_weight="auto"),
    "128-64, Dropout 0,3, вес класса √5,2": dict(hidden_sizes=(128, 64), dropout=0.3, pos_weight="sqrt"),
    "256-128, Dropout 0,3, вес класса √5,2": dict(hidden_sizes=(256, 128), dropout=0.3, pos_weight="sqrt"),
    "256-128, Dropout 0,3, вес √5,2, остановка по потерям":
        dict(hidden_sizes=(256, 128), dropout=0.3, pos_weight="sqrt", monitor="valid_loss"),
}
MODEL2_COMMON = dict(epochs=150, learning_rate=1e-3, batch_norm=True,
                     early_stopping_patience=20, monitor="valid_f1")
SELECTION_SEEDS = (42, 1, 7)


def select_model2_config(prepared: dict, candidates=None, seeds=SELECTION_SEEDS, log=print):
    """
    Выбирает конфигурацию улучшенной нейросети по среднему F1 на проверочной
    выборке (с подобранным порогом) за несколько запусков. Тестовая выборка
    в выборе не участвует.

    :return: (параметры лучшей конфигурации, таблица результатов)
    """
    import pandas as pd

    from src.evaluation import find_best_threshold

    candidates = candidates or MODEL2_CANDIDATES
    rows = []
    for name, params in candidates.items():
        full = {**MODEL2_COMMON, **params}
        scores = []
        for seed in seeds:
            net, _, _ = train_mlp(prepared, seed=seed, log=lambda message: None, **full)
            valid_proba = net.predict_proba(prepared["X_valid"]).numpy()
            scores.append(find_best_threshold(prepared["y_valid"], valid_proba)[1])
        rows.append({"Вариант": name, **{f"F1, seed {s}": round(v, 4) for s, v in zip(seeds, scores)},
                     "Средний F1 на проверке": round(float(np.mean(scores)), 4)})
        log(f"{name}: средний F1 на проверке {np.mean(scores):.4f}")
    table = pd.DataFrame(rows).sort_values("Средний F1 на проверке", ascending=False).reset_index(drop=True)
    best_name = table.loc[0, "Вариант"]
    return {**MODEL2_COMMON, **candidates[best_name]}, table
