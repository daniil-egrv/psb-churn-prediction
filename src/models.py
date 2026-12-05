# -*- coding: utf-8 -*-
# =============================================================================
# Автор: Егоров Даниил Андреевич.
# Тема ВКР: Прогнозирование оттока клиентской базы с помощью методов
# машинного обучения.
# -----------------------------------------------------------------------------
# Модуль описывает модели учебного прототипа прогнозирования оттока
# держателей кредитных карт: нейросеть-перцептрон (MLP) на PyTorch и
# вспомогательные функции сохранения и загрузки моделей. Модели обучаются
# на открытом наборе BankChurners (Kaggle, лицензия CC0); данные клиентов
# ПАО «Банк ПСБ» в прототипе не используются.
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


# ---------------------------------------------------------------------------
# Сохранение и загрузка нейросети
# ---------------------------------------------------------------------------

import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

# Корень проекта: файлы model1.pt, model2.pt, model3.joblib лежат в нём
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ModelLoadError(Exception):
    """Ошибка загрузки или сохранения модели с сообщением на русском."""


def _plain(value):
    """Приводит числа NumPy и вложенные структуры к обычным типам Python
    (так файл .pt можно безопасно загрузить с weights_only=True)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, torch.Tensor):
        return value.item()
    return value


def save_mlp(model: ChurnMLP, path, threshold: float = 0.5, name: str = "",
             feature_names=None, extra: dict | None = None) -> Path:
    """
    Сохраняет нейросеть в файл .pt в виде словаря.

    Поля словаря: тип модели, веса (state_dict), архитектура, порог решения,
    ФИО автора и тема ВКР, названия признаков и дополнительные сведения
    (параметры обучения, время, метрики, история по эпохам).
    """
    checkpoint = {
        "model_type": "mlp",
        "name": name,
        "author": AUTHOR,
        "thesis_topic": THESIS_TOPIC,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "architecture": model.config,
        "state_dict": model.state_dict(),
        "threshold": float(threshold),
        "feature_names": list(feature_names or []),
        "extra": _plain(extra or {}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    return path


def load_mlp(path) -> tuple[ChurnMLP, dict]:
    """
    Загружает нейросеть из файла .pt.

    :return: (модель в режиме прогноза, словарь сведений из файла)
    :raises ModelLoadError: если файла нет, он повреждён или это не нейросеть проекта
    """
    path = Path(path)
    if not path.exists():
        raise ModelLoadError(f"Файл модели «{path.name}» не найден.")
    try:
        # weights_only=True запрещает выполнение произвольного кода из файла
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ModelLoadError(f"Файл «{path.name}» повреждён или не является моделью PyTorch.") from exc
    if not isinstance(checkpoint, dict) or checkpoint.get("model_type") != "mlp":
        raise ModelLoadError(f"Файл «{path.name}» не содержит нейросеть этого проекта.")
    try:
        model = ChurnMLP(**checkpoint["architecture"])
        model.load_state_dict(checkpoint["state_dict"])
    except Exception as exc:
        raise ModelLoadError(f"Веса в файле «{path.name}» не подходят к архитектуре модели.") from exc
    model.eval()
    return model, checkpoint


# ---------------------------------------------------------------------------
# Модель сравнения: градиентный бустинг (scikit-learn)
# ---------------------------------------------------------------------------

import joblib  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402


def build_gradient_boosting(random_state: int = 42, max_iter: int = 300,
                            learning_rate: float = 0.1) -> HistGradientBoostingClassifier:
    """
    Создаёт модель сравнения HistGradientBoostingClassifier.

    Градиентный бустинг строит ансамбль решающих деревьев: каждое следующее
    дерево исправляет ошибки предыдущих. Ранняя остановка по внутренней
    проверочной части отключена, чтобы модель обучалась строго на тех же
    выборках, что и нейросеть.
    """
    return HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=learning_rate,
        early_stopping=False,
        random_state=random_state,
    )


def save_sklearn_model(model, path, threshold: float = 0.5, name: str = "",
                       feature_names=None, extra: dict | None = None) -> Path:
    """Сохраняет модель scikit-learn в файл .joblib вместе со сведениями о ней."""
    payload = {
        "model_type": "sklearn",
        "name": name,
        "author": AUTHOR,
        "thesis_topic": THESIS_TOPIC,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "threshold": float(threshold),
        "feature_names": list(feature_names or []),
        "extra": _plain(extra or {}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path)
    return path


def load_sklearn_model(path) -> tuple[object, dict]:
    """
    Загружает модель scikit-learn из файла .joblib.

    :raises ModelLoadError: если файла нет, он повреждён или в нём не модель проекта
    """
    path = Path(path)
    if not path.exists():
        raise ModelLoadError(f"Файл модели «{path.name}» не найден.")
    try:
        payload = joblib.load(path)
    except Exception as exc:
        raise ModelLoadError(f"Файл «{path.name}» повреждён или не является моделью joblib.") from exc
    if not isinstance(payload, dict) or payload.get("model_type") != "sklearn":
        raise ModelLoadError(f"Файл «{path.name}» не содержит модель этого проекта.")
    if not hasattr(payload.get("model"), "predict_proba"):
        raise ModelLoadError(f"Модель в файле «{path.name}» не умеет считать вероятности.")
    return payload["model"], payload


# ---------------------------------------------------------------------------
# Единый интерфейс загруженной модели
# ---------------------------------------------------------------------------

import numpy as np  # noqa: E402


class LoadedModel:
    """
    Обёртка, через которую приложение работает с любой моделью проекта
    одинаково: нейросетью (.pt) или моделью scikit-learn (.joblib).
    """

    def __init__(self, model, kind: str, info: dict, path=None):
        """
        :param model: объект модели (ChurnMLP или модель scikit-learn)
        :param kind: тип модели — "mlp" или "sklearn"
        :param info: сведения из файла (порог, название, автор, параметры)
        :param path: путь к файлу, из которого модель загружена
        """
        self.model = model
        self.kind = kind
        self.info = info
        self.path = Path(path) if path else None
        self.threshold = float(info.get("threshold", 0.5))
        self.name = info.get("name") or (self.path.name if self.path else kind)

    def predict_proba(self, x) -> np.ndarray:
        """Возвращает вероятности ухода для матрицы признаков (после преобразователя)."""
        x = np.asarray(x, dtype=np.float32)
        if self.kind == "mlp":
            return self.model.predict_proba(x).numpy().astype(float)
        return self.model.predict_proba(x)[:, 1].astype(float)

    def predict(self, x) -> np.ndarray:
        """Возвращает решения 0/1 («останется» / «уйдёт») по порогу модели."""
        return (self.predict_proba(x) >= self.threshold).astype(int)

    def describe(self) -> str:
        """Краткое описание модели для вывода в интерфейсе."""
        kind_ru = "нейросеть MLP (PyTorch)" if self.kind == "mlp" else "градиентный бустинг (scikit-learn)"
        lines = [f"Модель: {self.name}", f"Тип: {kind_ru}", f"Порог решения: {self.threshold:.2f}"]
        if self.kind == "mlp":
            arch = self.info.get("architecture", {})
            lines.append(
                f"Архитектура: вход {arch.get('input_dim')} → "
                + " → ".join(str(h) for h in arch.get("hidden_sizes", [])) + " → 1"
                + (f", Dropout {arch.get('dropout')}" if arch.get("dropout") else "")
                + (", BatchNorm" if arch.get("batch_norm") else "")
            )
        extra = self.info.get("extra", {})
        if "training_time_sec" in extra:
            lines.append(f"Время обучения: {extra['training_time_sec']:.1f} с")
        lines.append(f"Автор: {self.info.get('author', '—')}")
        return "\n".join(lines)


def load_model(path) -> LoadedModel:
    """
    Загружает модель проекта из файла .pt (нейросеть) или .joblib (scikit-learn).

    :raises ModelLoadError: при неподдерживаемом расширении или повреждённом файле
    """
    if path is None or str(path).strip() == "":
        raise ModelLoadError("Файл модели не выбран.")
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".pt", ".pth"):
        model, info = load_mlp(path)
        return LoadedModel(model, "mlp", info, path)
    if suffix == ".joblib":
        model, info = load_sklearn_model(path)
        return LoadedModel(model, "sklearn", info, path)
    raise ModelLoadError(
        f"Неподдерживаемый формат «{suffix or 'без расширения'}». Выберите файл .pt или .joblib."
    )


def save_loaded_model(loaded: LoadedModel, path, feature_names=None) -> Path:
    """
    Сохраняет модель из обёртки LoadedModel в файл подходящего формата:
    нейросеть — в .pt, модель scikit-learn — в .joblib.

    :raises ModelLoadError: если расширение файла не подходит к типу модели
    """
    path = Path(path)
    expected = ".pt" if loaded.kind == "mlp" else ".joblib"
    if path.suffix.lower() != expected:
        raise ModelLoadError(f"Модель этого типа сохраняется в файл с расширением {expected}.")
    extra = loaded.info.get("extra", {})
    if loaded.kind == "mlp":
        return save_mlp(loaded.model, path, loaded.threshold, loaded.name, feature_names, extra)
    return save_sklearn_model(loaded.model, path, loaded.threshold, loaded.name, feature_names, extra)
