# -*- coding: utf-8 -*-
# =============================================================================
# Автор: Егоров Даниил Андреевич.
# Тема ВКР: Прогнозирование оттока клиентской базы с помощью методов
# машинного обучения.
# -----------------------------------------------------------------------------
# Модуль описывает модели прогнозирования оттока держателей кредитных карт
# ПАО «Банк ПСБ»: нейросеть-перцептрон (MLP) на PyTorch и вспомогательные
# функции сохранения и загрузки моделей.
# =============================================================================
"""Модели прогнозирования оттока держателей кредитных карт."""

# ФИО автора и тема ВКР хранятся в константах, чтобы записывать их
# в файлы сохранённых моделей
AUTHOR = "Егоров Даниил Андреевич"
THESIS_TOPIC = (
    "Прогнозирование оттока клиентской базы с помощью методов машинного обучения"
)

import torch
from torch import nn

# Размер скрытых слоёв первичной нейросети (по плану работы: 64 и 32)
DEFAULT_HIDDEN_SIZES = (64, 32)


class ChurnMLP(nn.Module):
    """
    Многослойный перцептрон (MLP) для прогнозирования оттока.

    Архитектура первичной модели:
        вход (35 признаков) → Linear(64) → ReLU → Linear(32) → ReLU → Linear(1) → Sigmoid

    Каждый полносвязный слой вычисляет h = f(W·x + b), где W — матрица весов,
    b — вектор смещений, f — функция активации ReLU(z) = max(0, z).
    Выходной нейрон с сигмоидой σ(z) = 1 / (1 + e^(−z)) даёт вероятность ухода.

    Дополнительные параметры (Dropout, BatchNorm) используются в улучшенной модели.
    """

    def __init__(self, input_dim: int, hidden_sizes=DEFAULT_HIDDEN_SIZES,
                 dropout: float = 0.0, batch_norm: bool = False):
        """
        :param input_dim: число входных признаков
        :param hidden_sizes: размеры скрытых слоёв
        :param dropout: доля случайно отключаемых нейронов (0 — без Dropout)
        :param batch_norm: добавлять ли нормализацию пакета после линейного слоя
        """
        super().__init__()
        # Сохраняем параметры архитектуры, чтобы записать их в файл модели
        self.config = {
            "input_dim": int(input_dim),
            "hidden_sizes": [int(h) for h in hidden_sizes],
            "dropout": float(dropout),
            "batch_norm": bool(batch_norm),
        }
        layers = []
        previous = input_dim
        # Собираем скрытые слои: Linear → (BatchNorm) → ReLU → (Dropout)
        for size in hidden_sizes:
            layers.append(nn.Linear(previous, size))
            if batch_norm:
                layers.append(nn.BatchNorm1d(size))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            previous = size
        # Выходной слой: один нейрон (логит ухода)
        layers.append(nn.Linear(previous, 1))
        self.body = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Прямой проход: возвращает логит z (до сигмоиды).

        Сигмоида применяется в функции потерь BCEWithLogitsLoss (так численно
        устойчивее) и в методе predict_proba при прогнозе.
        """
        return self.body(x)

    @torch.no_grad()
    def predict_proba(self, x) -> "torch.Tensor":
        """Возвращает вероятности ухода σ(z) для матрицы признаков."""
        self.eval()
        x = torch.as_tensor(x, dtype=torch.float32)
        return torch.sigmoid(self.forward(x)).squeeze(1)


def count_parameters(model: nn.Module) -> int:
    """Считает число обучаемых параметров нейросети."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
