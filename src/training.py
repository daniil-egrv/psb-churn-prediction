# -*- coding: utf-8 -*-
"""
Модуль обучения моделей прогнозирования оттока.

Содержит цикл обучения нейросети MLP по эпохам: после каждой эпохи
считаются потери и F1 на обучающей и проверочной выборках, замеряется время.
"""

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
    # Детерминированные алгоритмы PyTorch (на процессоре это не замедляет обучение)
    torch.use_deterministic_algorithms(True, warn_only=True)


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
              batch_size: int = BATCH_SIZE, pos_weight: float | None = None, log=print):
    """
    Обучает нейросеть MLP по эпохам.

    :param prepared: результат preprocessing.prepare_data
    :param epochs: число эпох
    :param learning_rate: скорость обучения оптимизатора Adam
    :param hidden_sizes: размеры скрытых слоёв
    :param seed: зерно генератора случайных чисел
    :param pos_weight: вес класса «ушёл» в функции потерь (None — без веса,
        "auto" — вычислить по обучающей выборке)
    :param log: функция вывода сообщений о ходе обучения
    :return: (модель, история по эпохам, время обучения в секундах)
    """
    set_seed(seed)
    model = ChurnMLP(prepared["X_train"].shape[1], hidden_sizes)
    loader = make_dataloader(prepared["X_train"], prepared["y_train"],
                             batch_size=batch_size, shuffle=True, seed=seed)
    # BCEWithLogitsLoss = сигмоида + бинарная кросс-энтропия (BCE) в одной функции;
    # pos_weight усиливает штраф за ошибки на ушедших клиентах
    if pos_weight == "auto":
        pos_weight = compute_pos_weight(prepared["y_train"])
    weight_tensor = None if pos_weight is None else torch.tensor([float(pos_weight)])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = {"epoch": [], "train_loss": [], "valid_loss": [],
               "train_f1": [], "valid_f1": [], "epoch_time": []}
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
    training_time = time.perf_counter() - start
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
