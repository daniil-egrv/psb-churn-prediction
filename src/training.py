# -*- coding: utf-8 -*-
"""
Модуль обучения моделей прогнозирования оттока.

Содержит цикл обучения нейросети MLP по эпохам с замером времени.
"""

import random
import time

import numpy as np
import torch
from torch import nn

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


def train_mlp(prepared: dict, epochs: int = DEFAULT_EPOCHS,
              learning_rate: float = DEFAULT_LEARNING_RATE,
              hidden_sizes=DEFAULT_HIDDEN_SIZES, seed: int = RANDOM_STATE,
              batch_size: int = BATCH_SIZE, log=print):
    """
    Обучает нейросеть MLP по эпохам.

    :param prepared: результат preprocessing.prepare_data
    :param epochs: число эпох
    :param learning_rate: скорость обучения оптимизатора Adam
    :param hidden_sizes: размеры скрытых слоёв
    :param seed: зерно генератора случайных чисел
    :param log: функция вывода сообщений о ходе обучения
    :return: (модель, история по эпохам, время обучения в секундах)
    """
    set_seed(seed)
    model = ChurnMLP(prepared["X_train"].shape[1], hidden_sizes)
    loader = make_dataloader(prepared["X_train"], prepared["y_train"],
                             batch_size=batch_size, shuffle=True, seed=seed)
    # BCEWithLogitsLoss = сигмоида + бинарная кросс-энтропия (BCE) в одной функции
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = {"epoch": [], "train_loss": []}
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, loader, loss_fn, optimizer)
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        log(f"Эпоха {epoch:3d}/{epochs}: потери на обучении {train_loss:.4f}")
    training_time = time.perf_counter() - start
    return model, history, training_time
