# -*- coding: utf-8 -*-
"""
Веб-интерфейс сервиса прогнозирования оттока держателей кредитных карт (Gradio).

Весь текст интерфейса — на русском языке. Приложение состоит из вкладок:
«Данные», «Обучение», «Модель», «Прогноз», «Сравнение», «О сервисе».
"""

from pathlib import Path

import gradio as gr
import pandas as pd

from src import data as data_module
from src import evaluation as ev
from src import models
from src import pipeline
from src import preprocessing as prep
from src import training
from src import visualization as viz
from src.data import PROJECT_ROOT, DataLoadError
from src.models import AUTHOR, THESIS_TOPIC

# Папка, куда приложение сохраняет файлы пользователя (наборы, модели, прогнозы)
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Заголовок приложения
APP_TITLE = "Сервис прогнозирования оттока держателей кредитных карт"

# Скрипт для заголовка страницы: принудительно включаем русский язык встроенных
# подписей Gradio (кнопки загрузки файлов, «Очистить» и т.п.) независимо от
# языка браузера пользователя
FORCE_RUSSIAN_HEAD = """
<script>
  Object.defineProperty(navigator, "language", {get: () => "ru-RU"});
  Object.defineProperty(navigator, "languages", {get: () => ["ru-RU", "ru"]});
</script>
"""


# Стили страницы. Gradio 6.33 показывает в заголовке всплывающего окна тип
# сообщения на английском («Error», «Warning», «Info») и не использует параметр
# title, поэтому заголовок заменяется русским текстом средствами CSS (БР-01)
RUSSIAN_TOAST_CSS = """
.toast-title { font-size: 0 !important; }
.toast-title::before { font-size: var(--text-lg, 16px); }
.toast-title.error::before { content: "Ошибка"; }
.toast-title.warning::before { content: "Предупреждение"; }
.toast-title.info::before { content: "Сообщение"; }
.toast-title.success::before { content: "Готово"; }
"""


class AppState:
    """
    Состояние сеанса пользователя: загруженный набор, подготовленные выборки,
    текущая модель. Для каждого пользователя Gradio создаёт свою копию.
    """

    def __init__(self):
        self.raw_df = None          # исходная таблица в том виде, как загружена
        self.clean_df = None        # очищенный набор (после prepare_dataset)
        self.source = ""            # описание источника данных
        self.prepared = None        # выборки после preprocessing.prepare_data
        self.is_reference = False   # загружен ли стандартный набор BankChurners
        self.model = None           # текущая модель (models.LoadedModel)
        self.last_history = None    # история последнего обучения
        # Тестовая выборка набора, на котором обучена текущая модель
        # (заполняется только при обучении в приложении на своём наборе)
        self.model_test = None

    def require_data(self):
        """Проверяет, что набор данных загружен, иначе выводит ошибку на русском."""
        if self.prepared is None:
            raise fail("Сначала загрузите набор данных на вкладке «Данные».")

    def require_model(self):
        """Проверяет, что модель обучена или загружена."""
        if self.model is None:
            raise fail("Сначала обучите модель на вкладке «Обучение» или загрузите её на вкладке «Модель».")


def fail(message: str) -> gr.Error:
    """Создаёт ошибку Gradio с русским заголовком всплывающего окна (БР-01)."""
    return gr.Error(message, title="Ошибка")


def warn(message: str) -> None:
    """Показывает предупреждение с русским заголовком (БР-01)."""
    gr.Warning(message, title="Предупреждение")


def notify(message: str) -> None:
    """Показывает уведомление об успешном действии с русским заголовком (БР-01)."""
    gr.Info(message, title="Готово")


def output_path(file_name: str) -> Path:
    """Возвращает путь для сохранения файла в папке outputs/ (папка создаётся)."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Убираем из имени символы, недопустимые в именах файлов
    safe = "".join(ch for ch in file_name if ch not in '\\/:*?"<>|').strip() or "file"
    return OUTPUT_DIR / safe


# ---------------------------------------------------------------------------
# Вкладка «Данные»
# ---------------------------------------------------------------------------

# Сколько первых строк набора показывать в таблице просмотра
PREVIEW_ROWS = 10


# Очищенный стандартный набор BankChurners (читается один раз за сеанс):
# с ним сравниваются загруженные наборы и на нём сравниваются модели
_REFERENCE_CACHE = {}


def reference_dataset() -> pd.DataFrame | None:
    """Очищенная локальная копия BankChurners или None, если файла нет."""
    if "clean" not in _REFERENCE_CACHE:
        try:
            _REFERENCE_CACHE["clean"] = data_module.prepare_dataset(data_module.load_local())
        except DataLoadError:
            return None
    return _REFERENCE_CACHE["clean"]


def is_reference_dataset(clean: pd.DataFrame) -> bool:
    """
    True, если загруженный набор совпадает со стандартным BankChurners
    строка в строку. Только для него подходят сохранённые индексы разбиения.
    """
    reference = reference_dataset()
    if reference is None or len(reference) != len(clean):
        return False
    try:
        pd.testing.assert_frame_equal(
            reference.reset_index(drop=True), clean.reset_index(drop=True), check_dtype=False)
    except AssertionError:
        return False
    return True


def build_dataset(raw_df: pd.DataFrame) -> tuple:
    """
    Очищает и проверяет набор, делит его на выборки и преобразует признаки.

    Для стандартного набора BankChurners используются сохранённые индексы
    разбиения (data/split_indices.json), для любого другого набора разбиение
    выполняется заново с тем же random_state. Признаки преобразуются
    сохранённым преобразователем preprocessor.joblib.

    :return: (очищенный набор, подготовленные выборки, признак стандартного набора)
    :raises DataLoadError: если набор нельзя использовать (текст на русском)
    """
    try:
        clean = data_module.prepare_dataset(raw_df)
        clean = prep.check_training_data(clean)
        is_reference = prep.SPLIT_FILE.exists() and is_reference_dataset(clean)
        split = prep.load_split_indices() if is_reference else prep.split_dataset(clean)
        preprocessor = prep.load_preprocessor() if prep.PREPROCESSOR_FILE.exists() else None
        prepared = prep.prepare_data(clean, split=split, preprocessor=preprocessor)
    except DataLoadError:
        raise
    except (ValueError, KeyError, TypeError) as exc:
        raise DataLoadError(f"Набор не удалось подготовить к обучению: {exc}") from exc
    return clean, prepared, is_reference


def set_dataset(state: AppState, raw_df: pd.DataFrame, source: str) -> str:
    """
    Подготавливает набор (см. build_dataset) и запоминает его в состоянии.

    Состояние меняется только после успешной подготовки: при ошибке
    ранее загруженный набор остаётся в силе.

    :return: текст сводки о наборе для вывода в интерфейсе
    """
    clean, prepared, is_reference = build_dataset(raw_df)
    state.raw_df, state.clean_df, state.source = raw_df, clean, source
    state.prepared, state.is_reference = prepared, is_reference
    split = prepared["split"]
    churn = clean[data_module.TARGET_COLUMN].mean()
    sizes = ", ".join(f"{name} — {len(idx)}" for name, idx in
                      zip(("обучение", "проверка", "тест"), (split["train"], split["valid"], split["test"])))
    split_note = ("сохранённое разбиение из data/split_indices.json" if is_reference
                  else "новое разбиение этого набора (random_state = 42)")
    return (f"**Набор загружен.** Источник: {source}.\n\n"
            f"Строк: {len(raw_df)}, столбцов: {raw_df.shape[1]}. Доля ушедших клиентов: {churn:.1%}.\n\n"
            f"Выборки (60/20/20): {sizes}; {split_note}.")


def _load_and_show(state: AppState, loader, *args):
    """Общая логика кнопок загрузки: загрузить, проверить и показать первые строки."""
    try:
        raw_df, source = loader(*args)
        summary = set_dataset(state, raw_df, source)
    except (DataLoadError, ValueError) as exc:
        # Ошибку показываем всплывающим сообщением и в поле статуса
        warn(str(exc))
        return state, f"**Ошибка:** {exc}", gr.update()
    return state, summary, raw_df.head(PREVIEW_ROWS)


def on_load_url(url: str, state: AppState):
    """Кнопка «Загрузить по ссылке»."""
    return _load_and_show(state, lambda u: (data_module.load_from_url(u), f"ссылка {u.strip()}"), url)


def on_load_local(state: AppState):
    """Кнопка «Загрузить локальную копию»."""
    return _load_and_show(state, lambda: (data_module.load_local(), "локальный файл data/BankChurners.csv"))


def on_upload_csv(file, state: AppState):
    """Загрузка своего CSV-файла с диска."""
    def loader(f):
        if f is None:
            raise DataLoadError("Файл не выбран.")
        path = Path(f if isinstance(f, str) else f.name)
        return data_module.load_user_csv(path), f"файл {path.name}"
    return _load_and_show(state, loader, file)


def on_save_dataset(kind: str, file_name: str, state: AppState):
    """
    Кнопка «Сохранить набор»: записывает исходный или очищенный набор в CSV.

    :return: путь к файлу (для скачивания) и сообщение о результате
    """
    state.require_data()
    df = state.clean_df if kind.startswith("Очищенный") else state.raw_df
    name = (file_name or "").strip() or "dataset.csv"
    if not name.lower().endswith(".csv"):
        name += ".csv"
    try:
        path = data_module.save_dataset(df, output_path(name))
    except DataLoadError as exc:
        raise fail(str(exc)) from exc
    return str(path), f"Набор сохранён в файл **{path.name}** ({len(df)} строк). Скачайте его по ссылке ниже."


def on_analyze(state: AppState):
    """
    Кнопка «Проанализировать набор»: отчёт о качестве данных и графики
    (распределение классов, матрица корреляций, доля оттока по категориям).
    """
    state.require_data()
    clean = state.clean_df
    report = data_module.quality_report(clean)
    churn = clean[data_module.TARGET_COLUMN].mean()
    text = (f"Строк: **{len(clean)}**, полных дубликатов: **{report.attrs['duplicates']}**, "
            f"пропусков: **{int(report['Пропусков'].sum())}**, значений «Unknown»: "
            f"**{int(report['Unknown'].sum())}**. Доля ушедших: **{churn:.1%}** — классы несбалансированы, "
            "поэтому качество моделей оценивается по F1 и полноте по классу «ушёл».")
    categorical = [c for c in clean.columns if not pd.api.types.is_numeric_dtype(clean[c])]
    return (text, report, viz.plot_class_distribution(clean), viz.plot_correlation_matrix(clean),
            viz.plot_categorical_churn(clean, categorical))


def build_data_tab(state: gr.State):
    """Вкладка «Данные»: загрузка по ссылке, из файла, просмотр."""
    with gr.Tab("Данные"):
        gr.Markdown("### Загрузка набора данных о держателях кредитных карт")
        with gr.Row():
            url_box = gr.Textbox(value=data_module.DATA_URL, label="Прямая ссылка на CSV-файл", scale=4)
            url_button = gr.Button("Загрузить по ссылке", variant="primary", scale=1)
        with gr.Row():
            local_button = gr.Button("Загрузить локальную копию (data/BankChurners.csv)")
            upload = gr.File(label="Или загрузите свой CSV-файл", file_types=[".csv"], type="filepath")
        status = gr.Markdown("Набор данных ещё не загружен.")
        # wrap=False: заголовки не переносятся по буквам, таблица прокручивается по горизонтали (БР-04)
        preview = gr.Dataframe(label=f"Первые {PREVIEW_ROWS} строк набора", interactive=False, wrap=False)
        url_button.click(on_load_url, [url_box, state], [state, status, preview])
        local_button.click(on_load_local, [state], [state, status, preview])
        upload.upload(on_upload_csv, [upload, state], [state, status, preview])
        gr.Markdown("### Сохранение набора в файл")
        with gr.Row():
            save_kind = gr.Radio(["Исходный набор", "Очищенный набор (без служебных столбцов, отток 0/1)"],
                                 value="Очищенный набор (без служебных столбцов, отток 0/1)",
                                 label="Что сохранить", scale=3)
            save_name = gr.Textbox(value="BankChurners_clean.csv", label="Имя файла", scale=2)
            save_button = gr.Button("Сохранить набор", scale=1)
        save_status = gr.Markdown()
        save_file = gr.File(label="Сохранённый файл", interactive=False)
        save_button.click(on_save_dataset, [save_kind, save_name, state], [save_file, save_status])
        gr.Markdown("### Анализ набора")
        analyze_button = gr.Button("Проанализировать набор")
        analysis_text = gr.Markdown()
        quality = gr.Dataframe(label="Качество данных по столбцам", interactive=False, wrap=False)
        with gr.Row():
            class_plot = gr.Plot(label="Распределение классов")
            corr_plot = gr.Plot(label="Матрица корреляций")
        category_plot = gr.Plot(label="Доля ушедших по категориям")
        analyze_button.click(on_analyze, [state], [analysis_text, quality, class_plot, corr_plot, category_plot])
    return status


# ---------------------------------------------------------------------------
# Вкладка «Обучение»
# ---------------------------------------------------------------------------

# Варианты моделей в выпадающем списке
MODEL_MLP = "Нейросеть MLP (PyTorch)"
MODEL_GB = "Градиентный бустинг (scikit-learn)"

# Ограничения параметров обучения (защита от случайного ввода огромных значений)
MAX_EPOCHS = 500
MIN_LEARNING_RATE, MAX_LEARNING_RATE = 1e-5, 1.0


def dataset_info(state: AppState) -> dict:
    """Сведения о наборе обучения, которые сохраняются в файле модели."""
    return {"standard_dataset": bool(state.is_reference), "dataset": state.source}


def trained_on_other_data(loaded) -> bool:
    """True, если в файле модели записано, что она обучена не на стандартном наборе."""
    return loaded.info.get("extra", {}).get("standard_dataset") is False


def check_training_params(epochs, learning_rate) -> tuple[int, float]:
    """
    Проверяет число эпох и скорость обучения, введённые пользователем.

    :raises gr.Error: с понятным сообщением на русском
    """
    try:
        epochs = int(epochs)
        learning_rate = float(learning_rate)
    except (TypeError, ValueError) as exc:
        raise fail("Число эпох и скорость обучения должны быть числами.") from exc
    if not 1 <= epochs <= MAX_EPOCHS:
        raise fail(f"Число эпох должно быть от 1 до {MAX_EPOCHS}.")
    if not MIN_LEARNING_RATE <= learning_rate <= MAX_LEARNING_RATE:
        raise fail(f"Скорость обучения должна быть от {MIN_LEARNING_RATE} до {MAX_LEARNING_RATE}.")
    return epochs, learning_rate


def on_train(model_kind: str, epochs, learning_rate, improved: bool, state: AppState,
             progress=gr.Progress()):
    """
    Кнопка «Обучить»: обучает выбранную модель на загруженном наборе.

    :return: состояние, журнал обучения, график потерь, таблица метрик на проверочной выборке
    """
    state.require_data()
    epochs, learning_rate = check_training_params(epochs, learning_rate)
    prepared = state.prepared
    log_lines = []
    progress(0, desc="Обучение модели…")
    if model_kind == MODEL_MLP:
        params = dict(epochs=epochs, learning_rate=learning_rate)
        if improved:
            # Из model2.pt берём настройки сети. Число эпох и скорость обучения
            # пользователь задал в форме, поэтому убираем эти два ключа до update().
            improved_params = pipeline.model2_params()
            improved_params.pop("epochs", None)
            improved_params.pop("learning_rate", None)
            params.update(improved_params)
        net, history, train_time = training.train_mlp(prepared, log=log_lines.append, **params)
        threshold = 0.5
        if improved:
            valid_proba = net.predict_proba(prepared["X_valid"]).numpy()
            threshold, _, _ = ev.find_best_threshold(prepared["y_valid"], valid_proba)
            log_lines.append(f"Подобран порог решения по F1 на проверочной выборке: {threshold:.2f}")
        info = {"name": f"Нейросеть, обучена в приложении ({'улучшенная' if improved else 'первичная'})",
                "architecture": net.config, "threshold": threshold, "author": AUTHOR,
                "extra": {"training_time_sec": train_time, **dataset_info(state),
                          **{k: v for k, v in params.items()}}}
        state.model = models.LoadedModel(net, "mlp", info)
    else:
        booster, train_time = training.train_gradient_boosting(
            prepared, max_iter=epochs, learning_rate=learning_rate, log=log_lines.append)
        history = training.gradient_boosting_history(booster, prepared)
        info = {"name": "Градиентный бустинг, обучен в приложении", "threshold": 0.5, "author": AUTHOR,
                "extra": {"training_time_sec": train_time, "max_iter": epochs, "learning_rate": learning_rate,
                          **dataset_info(state)}}
        state.model = models.LoadedModel(booster, "sklearn", info)
    state.last_history = history
    # Модель, обученную на своём наборе, сравниваем на тесте этого же набора
    state.model_test = (None if state.is_reference
                        else (prepared["X_test"], prepared["y_test"], state.source))
    progress(1, desc="Готово")
    log_lines.append(f"Время обучения: {train_time:.1f} с")
    x_label = "Эпоха" if model_kind == MODEL_MLP else "Итерация (число деревьев)"
    figure = viz.plot_loss_curve(history, title=f"Изменение функции потерь ({x_label.lower()})",
                                 x_label=x_label)
    metrics = ev.compute_metrics(prepared["y_valid"], state.model.predict_proba(prepared["X_valid"]),
                                 state.model.threshold)
    table = pd.DataFrame({"Метрика": [ev.METRIC_NAMES_RU[k] for k in metrics],
                          "Проверочная выборка": [ev.format_metric(v) for v in metrics.values()]})
    return state, "\n".join(log_lines), figure, table


def on_save_model(file_name: str, state: AppState):
    """Кнопка «Сохранить модель в файл»: записывает текущую модель в outputs/."""
    state.require_model()
    extension = ".pt" if state.model.kind == "mlp" else ".joblib"
    name = (file_name or "").strip() or "model"
    # Если пользователь не указал расширение, добавляем подходящее
    if not name.lower().endswith(extension):
        name = Path(name).stem + extension
    feature_names = state.prepared["feature_names"] if state.prepared else None
    try:
        path = models.save_loaded_model(state.model, output_path(name), feature_names)
    except (models.ModelLoadError, OSError) as exc:
        raise fail(f"Не удалось сохранить модель: {exc}") from exc
    return str(path), f"Модель сохранена в файл **{path.name}**. Скачайте его по ссылке ниже."


def build_training_tab(state: gr.State):
    """Вкладка «Обучение»: выбор модели, параметры, график потерь."""
    with gr.Tab("Обучение"):
        gr.Markdown("### Обучение модели на загруженном наборе")
        with gr.Row():
            model_kind = gr.Radio([MODEL_MLP, MODEL_GB], value=MODEL_MLP, label="Модель")
            improved = gr.Checkbox(value=True, label="Улучшенная нейросеть (параметры model2.pt): Dropout, "
                                                    "BatchNorm, вес класса, ранняя остановка, подбор порога")
        with gr.Row():
            epochs = gr.Slider(1, MAX_EPOCHS, value=150, step=1,
                               label="Число эпох (для бустинга — число деревьев)")
            learning_rate = gr.Number(value=0.001, label="Скорость обучения", minimum=MIN_LEARNING_RATE)
        train_button = gr.Button("Обучить", variant="primary")
        with gr.Row():
            log_box = gr.Textbox(label="Журнал обучения", lines=12, max_lines=12, autoscroll=True)
            loss_plot = gr.Plot(label="График потерь")
        metrics_table = gr.Dataframe(label="Метрики на проверочной выборке", interactive=False)
        train_button.click(on_train, [model_kind, epochs, learning_rate, improved, state],
                           [state, log_box, loss_plot, metrics_table])
        gr.Markdown("### Сохранение обученной модели")
        with gr.Row():
            model_name = gr.Textbox(value="my_model", label="Имя файла (.pt для нейросети, .joblib для бустинга)",
                                    scale=3)
            save_button = gr.Button("Сохранить модель в файл", scale=1)
        save_status = gr.Markdown()
        save_file = gr.File(label="Файл модели", interactive=False)
        save_button.click(on_save_model, [model_name, state], [save_file, save_status])

        # При выборе бустинга подставляем подходящие значения параметров
        def on_kind_change(kind):
            if kind == MODEL_GB:
                return gr.update(value=300), gr.update(value=0.1), gr.update(interactive=False)
            return gr.update(value=150), gr.update(value=0.001), gr.update(interactive=True)

        model_kind.change(on_kind_change, [model_kind], [epochs, learning_rate, improved])


# ---------------------------------------------------------------------------
# Вкладка «Модель»
# ---------------------------------------------------------------------------

# Готовые модели из репозитория, которые можно выбрать без загрузки файла
BUILTIN_MODELS = {
    "model1.pt — первичная нейросеть": PROJECT_ROOT / "model1.pt",
    "model2.pt — улучшенная нейросеть": PROJECT_ROOT / "model2.pt",
    "model3.joblib — градиентный бустинг": PROJECT_ROOT / "model3.joblib",
}

# Число признаков после преобразователя: модель должна ожидать столько же входов
EXPECTED_INPUTS = len(prep.NUMERIC_FEATURES) + sum(len(v) for v in prep.CATEGORY_VALUES.values())


def activate_model(state: AppState, path) -> str:
    """
    Загружает модель из файла, проверяет число входов и делает её текущей.

    :return: описание модели для вывода
    :raises gr.Error: если файл не подходит
    """
    try:
        loaded = models.load_model(path)
    except models.ModelLoadError as exc:
        raise fail(str(exc)) from exc
    n_inputs = (loaded.info.get("architecture", {}).get("input_dim") if loaded.kind == "mlp"
                else getattr(loaded.model, "n_features_in_", None))
    if n_inputs is not None and n_inputs != EXPECTED_INPUTS:
        raise fail(f"Модель ожидает {n_inputs} признаков, а сервис готовит {EXPECTED_INPUTS}. "
                       "Файл обучен на другом наборе признаков.")
    state.model = loaded
    state.model_test = None
    return loaded.describe()


def on_load_model_file(file, state: AppState):
    """Загрузка модели из файла пользователя (.pt или .joblib)."""
    if file is None:
        raise fail("Файл модели не выбран.")
    path = Path(file if isinstance(file, str) else file.name)
    description = activate_model(state, path)
    notify("Модель загружена")
    return state, description


def on_load_builtin(choice: str, state: AppState):
    """Загрузка одной из готовых моделей репозитория."""
    if choice not in BUILTIN_MODELS:
        raise fail("Выберите модель из списка.")
    description = activate_model(state, BUILTIN_MODELS[choice])
    notify("Модель загружена")
    return state, description


def on_importance(state: AppState, progress=gr.Progress()):
    """
    Кнопка «Рассчитать важность признаков» для текущей модели (по проверочной выборке).
    Показывает, какие признаки сильнее всего влияют на прогноз ухода.
    """
    state.require_model()
    if state.prepared is None:
        try:
            set_dataset(state, data_module.load_local(), "локальный файл data/BankChurners.csv")
        except DataLoadError as exc:
            raise fail(str(exc)) from exc
    progress(0, desc="Перемешивание признаков…")
    prepared = state.prepared
    groups = ev.feature_groups_from_names(prepared["feature_names"], prep.NUMERIC_FEATURES,
                                          prep.CATEGORICAL_FEATURES)
    table = ev.permutation_importance(state.model, prepared["X_valid"], prepared["y_valid"], groups)
    figure = viz.plot_feature_importance(table, f"Важность признаков: {state.model.name}")
    shown = pd.DataFrame({"Признак": [viz.ru(f) for f in table["feature"]],
                          "Падение ROC-AUC": table["importance"].round(4),
                          "Отклонение": table["std"].round(4)})
    return shown, figure


def build_model_tab(state: gr.State):
    """Вкладка «Модель»: загрузка обученной модели из файла."""
    with gr.Tab("Модель"):
        gr.Markdown("### Загрузка обученной модели")
        with gr.Row():
            builtin = gr.Dropdown(list(BUILTIN_MODELS), value=list(BUILTIN_MODELS)[1],
                                  label="Готовая модель из репозитория", scale=3)
            builtin_button = gr.Button("Загрузить выбранную", variant="primary", scale=1)
        model_file = gr.File(label="Или загрузите свой файл модели (.pt или .joblib)",
                             file_types=[".pt", ".joblib"], type="filepath")
        description = gr.Textbox(label="Текущая модель", lines=7, interactive=False,
                                 value="Модель не загружена.")
        builtin_button.click(on_load_builtin, [builtin, state], [state, description])
        model_file.upload(on_load_model_file, [model_file, state], [state, description])
        gr.Markdown("### Важность признаков текущей модели\n"
                    "Показывает, насколько ухудшается качество (ROC-AUC) на проверочной выборке, "
                    "если перемешать значения признака: чем больше падение, тем важнее признак.")
        importance_button = gr.Button("Рассчитать важность признаков")
        with gr.Row():
            importance_table = gr.Dataframe(label="Важность признаков", interactive=False)
            importance_plot = gr.Plot(label="Диаграмма важности")
        importance_button.click(on_importance, [state], [importance_table, importance_plot])
    return description


# ---------------------------------------------------------------------------
# Вкладка «Прогноз»: один клиент
# ---------------------------------------------------------------------------

# Значения по умолчанию в форме клиента (типичный клиент из набора)
DEFAULT_CLIENT = {
    "Customer_Age": 46, "Dependent_count": 2, "Total_Relationship_Count": 4,
    "Months_Inactive_12_mon": 2, "Contacts_Count_12_mon": 2, "Credit_Limit": 4549,
    "Total_Revolving_Bal": 1276, "Total_Amt_Chng_Q4_Q1": 0.736, "Total_Trans_Amt": 3899,
    "Total_Trans_Ct": 67, "Total_Ct_Chng_Q4_Q1": 0.702, "Avg_Utilization_Ratio": 0.176,
    "Gender": "F", "Education_Level": "Graduate", "Marital_Status": "Married",
    "Income_Category": "Less than $40K", "Card_Category": "Blue",
}

# Русские подписи значений категориальных признаков в выпадающих списках
# Русские подписи значений категорий (хранятся в src/data.py)
CATEGORY_LABELS_RU = data_module.CATEGORY_LABELS_RU


def current_preprocessor(state: AppState):
    """Возвращает преобразователь признаков: из загруженного набора или из файла."""
    if state.prepared is not None:
        return state.prepared["preprocessor"]
    try:
        return prep.load_preprocessor()
    except DataLoadError as exc:
        raise fail(str(exc)) from exc


def predict_table(state: AppState, clients: pd.DataFrame) -> pd.DataFrame:
    """
    Прогноз для таблицы клиентов: проверка данных, преобразование, вероятности.

    :return: таблица с вероятностью ухода и решением для каждого клиента
    :raises gr.Error: при ошибках во входных данных
    """
    state.require_model()
    try:
        checked = prep.validate_client_data(clients)
    except DataLoadError as exc:
        raise fail(str(exc)) from exc
    features = prep.transform_features(current_preprocessor(state), checked)
    probabilities = state.model.predict_proba(features)
    # Сначала сравниваем с порогом, потом округляем для таблицы.
    # Например, 0,62996 на экране превратится в 0,6300, хотя до порога 0,63
    # немного не хватает. Если округлить раньше, решение изменится.
    decisions = probabilities >= state.model.threshold
    result = clients.copy()
    result["Вероятность ухода"] = probabilities.round(4)
    result["Решение"] = ["уйдёт" if d else "останется" for d in decisions]
    return result


def on_predict_one(state: AppState, *values):
    """
    Кнопка «Рассчитать прогноз» для одного клиента из формы.

    При ошибке ввода прежний результат очищается (БР-03), чтобы пользователь
    не принял прогноз по старым данным за прогноз по новым.
    """
    client = pd.DataFrame([dict(zip(prep.MODEL_FEATURES, values))])
    try:
        result = predict_table(state, client)
    except gr.Error as exc:
        warn(exc.message)
        return None, f"**Прогноз не выполнен.** {exc.message}"
    probability = float(result["Вероятность ухода"].iloc[0])
    decision = result["Решение"].iloc[0]
    verdict = ("**Клиент, вероятно, уйдёт** — рекомендуется предложение по удержанию."
               if decision == "уйдёт" else "**Клиент, вероятно, останется.**")
    text = (f"### Вероятность ухода: {probability:.1%}\n\n{verdict}\n\n"
            f"Модель: {state.model.name}; порог решения: {state.model.threshold:.2f}.")
    return {"уйдёт": probability, "останется": 1 - probability}, text


def build_single_prediction(state: gr.State):
    """Форма ввода данных одного клиента и вывод прогноза."""
    gr.Markdown("### Прогноз для одного клиента")
    inputs = []
    with gr.Row():
        with gr.Column():
            gr.Markdown("**Числовые признаки**")
            for col in prep.NUMERIC_FEATURES:
                # Числовые поля — текстовые, чтобы сервис сам проверял ввод
                # и сообщал об ошибке на русском (например, буквы вместо числа)
                inputs.append(gr.Textbox(value=str(DEFAULT_CLIENT[col]), label=viz.ru(col), max_lines=1))
        with gr.Column():
            gr.Markdown("**Категориальные признаки**")
            for col in prep.CATEGORICAL_FEATURES:
                choices = [(CATEGORY_LABELS_RU.get(v, v), v) for v in prep.CATEGORY_VALUES[col]]
                inputs.append(gr.Dropdown(choices, value=DEFAULT_CLIENT[col], label=viz.ru(col)))
            predict_button = gr.Button("Рассчитать прогноз", variant="primary")
            probability = gr.Label(label="Вероятность", num_top_classes=2)
            verdict = gr.Markdown()
    predict_button.click(on_predict_one, [state, *inputs], [probability, verdict])


# Границы сегментов риска по вероятности ухода и рекомендуемые действия
# менеджера по удержанию для каждого сегмента
RISK_SEGMENTS = [
    (0.70, "высокий", "персональный звонок менеджера и индивидуальное предложение"),
    (0.40, "средний", "предложение по снижению платы за обслуживание или повышенный кешбэк"),
    (0.15, "умеренный", "информирование о бонусной программе и новых продуктах"),
    (0.00, "низкий", "стандартное обслуживание"),
]


def risk_segment(probability: float) -> tuple[str, str]:
    """Возвращает сегмент риска и рекомендуемое действие для вероятности ухода."""
    for bound, name, action in RISK_SEGMENTS:
        if probability >= bound:
            return name, action
    return RISK_SEGMENTS[-1][1], RISK_SEGMENTS[-1][2]


def add_risk_columns(result: pd.DataFrame) -> pd.DataFrame:
    """Добавляет к результату прогноза столбцы «Сегмент риска» и «Рекомендация»."""
    segments = [risk_segment(p) for p in result["Вероятность ухода"]]
    result = result.copy()
    result["Сегмент риска"] = [seg for seg, _ in segments]
    result["Рекомендация"] = [action for _, action in segments]
    return result


def segment_summary(result: pd.DataFrame) -> pd.DataFrame:
    """Сводка по сегментам риска: число клиентов и средняя вероятность ухода."""
    order = [name for _, name, _ in RISK_SEGMENTS]
    summary = (result.groupby("Сегмент риска")["Вероятность ухода"]
               .agg(["count", "mean"]).reindex(order).fillna(0))
    return pd.DataFrame({
        "Сегмент риска": order,
        "Клиентов": summary["count"].astype(int).to_numpy(),
        "Средняя вероятность ухода, %": (summary["mean"] * 100).round(1).to_numpy(),
        "Рекомендация": [action for _, _, action in RISK_SEGMENTS],
    })


def on_predict_csv(file, state: AppState):
    """
    Прогноз по CSV-файлу со списком клиентов.

    :return: таблица результата (первые строки), путь к файлу с полным результатом, сводка
    """
    if file is None:
        raise fail("Файл со списком клиентов не выбран.")
    path = Path(file if isinstance(file, str) else file.name)
    try:
        clients = data_module.load_user_csv(path)
    except DataLoadError as exc:
        raise fail(str(exc)) from exc
    result = add_risk_columns(predict_table(state, clients))
    # Список клиентов сортируем по убыванию риска: первыми — кого удерживать
    result = result.sort_values("Вероятность ухода", ascending=False).reset_index(drop=True)
    # Сохраняем полный результат в CSV (UTF-8 с BOM, чтобы файл корректно открывался в Excel)
    out_path = output_path(f"{path.stem}_прогноз.csv")
    result.to_csv(out_path, index=False, encoding="utf-8-sig")
    leaving = int((result["Решение"] == "уйдёт").sum())
    summary = (f"Обработано клиентов: **{len(result)}**. Прогноз «уйдёт»: **{leaving}** "
               f"({leaving / len(result):.1%}). Полный результат сохранён в файл **{out_path.name}**.")
    first = ["Вероятность ухода", "Решение", "Сегмент риска", "Рекомендация"]
    shown = result[first + [c for c in result.columns if c not in first]]
    return shown.head(50), str(out_path), summary, segment_summary(result)


def build_batch_prediction(state: gr.State):
    """Прогноз по CSV-файлу со списком клиентов и сохранение результата."""
    gr.Markdown("### Прогноз по списку клиентов из CSV-файла\n"
                "Клиенты сортируются по убыванию вероятности ухода и делятся на сегменты риска "
                "с рекомендуемым действием менеджера. Файл должен содержать столбцы признаков набора BankChurners "
                "(лишние столбцы, например CLIENTNUM, сохраняются в результате без изменений).")
    csv_file = gr.File(label="CSV-файл со списком клиентов", file_types=[".csv"], type="filepath")
    batch_button = gr.Button("Рассчитать прогноз по файлу", variant="primary")
    batch_summary = gr.Markdown()
    segments = gr.Dataframe(label="Сегменты риска и рекомендуемые действия", interactive=False, wrap=False)
    batch_table = gr.Dataframe(label="Результат (первые 50 строк)", interactive=False, wrap=False)
    batch_file = gr.File(label="Скачать результат прогноза (CSV)", interactive=False)
    batch_button.click(on_predict_csv, [csv_file, state], [batch_table, batch_file, batch_summary, segments])


def build_prediction_tab(state: gr.State):
    """Вкладка «Прогноз»: один клиент и список клиентов из файла."""
    with gr.Tab("Прогноз"):
        build_single_prediction(state)
        build_batch_prediction(state)


# ---------------------------------------------------------------------------
# Вкладка «Сравнение»
# ---------------------------------------------------------------------------


def comparison_data() -> dict:
    """
    Тестовая выборка для сравнения моделей: локальная копия BankChurners,
    сохранённое разбиение и сохранённый преобразователь признаков.

    :raises DataLoadError: если нет набора, файла разбиения или преобразователя
    """
    if "prepared" not in _REFERENCE_CACHE:
        clean = reference_dataset()
        if clean is None:
            raise DataLoadError("Нет локальной копии набора data/BankChurners.csv.")
        if not prep.SPLIT_FILE.exists():
            raise DataLoadError("Нет файла разбиения data/split_indices.json.")
        _REFERENCE_CACHE["prepared"] = prep.prepare_data(
            clean, split=prep.load_split_indices(), preprocessor=prep.load_preprocessor())
    return _REFERENCE_CACHE["prepared"]


def on_compare(builtin_choices, uploaded_files, include_current: bool, state: AppState):
    """
    Кнопка «Сравнить модели»: метрики выбранных моделей на тестовой выборке.

    Встроенные модели сравниваем на одних и тех же клиентах из BankChurners.
    Их индексы сохранены в data/split_indices.json. Если пользователь обучил
    текущую модель на своём CSV, для неё берём тестовую часть этого CSV.
    Результат показываем отдельной строкой, так как выборки разные.

    :return: таблица метрик, диаграмма, путь к CSV-файлу, сводка
    """
    try:
        prepared = comparison_data()
    except DataLoadError as exc:
        raise fail(str(exc)) from exc
    entries = []
    for choice in builtin_choices or []:
        entries.append((choice, models.load_model(BUILTIN_MODELS[choice])))
    for file in uploaded_files or []:
        path = Path(file if isinstance(file, str) else file.name)
        try:
            entries.append((path.name, models.load_model(path)))
        except models.ModelLoadError as exc:
            raise fail(str(exc)) from exc
    notes = []
    own_test_entry = None
    if include_current and state.model is not None:
        name = f"Текущая: {state.model.name}"
        if state.model_test is not None:
            # Модель обучена на своём наборе: тест BankChurners может пересекаться
            # с её обучающими строками, поэтому считаем её метрики на тесте её набора
            own_test_entry = (name, state.model)
        else:
            entries.append((name, state.model))
    if not entries and own_test_entry is None:
        raise fail("Выберите хотя бы одну модель для сравнения.")
    for name, loaded in entries:
        if trained_on_other_data(loaded):
            notes.append(f"Модель «{name}» обучена не на стандартном наборе "
                         f"({loaded.info['extra'].get('dataset', 'источник не указан')}): её обучающие "
                         "клиенты могут входить в тестовую выборку, метрики могут быть завышены.")
    table = ev.compare_models(entries, prepared["X_test"], prepared["y_test"])
    if own_test_entry is not None:
        x_own, y_own, source = state.model_test
        own_row = ev.compare_models([own_test_entry], x_own, y_own, include_baseline=False)
        own_row["Модель"] = own_row["Модель"] + f" (тест своего набора, {len(y_own)} кл.)"
        table = pd.concat([table, own_row], ignore_index=True)
        notes.append(f"Текущая модель обучена на наборе «{source}», поэтому её метрики посчитаны на "
                     f"тестовой выборке этого набора ({len(y_own)} клиентов) и напрямую с остальными "
                     "моделями не сравнимы; на ROC-кривых и в охвате она не показана.")
    figure = viz.plot_model_comparison(table)
    summary = (f"Сравнение выполнено на тестовой выборке стандартного набора BankChurners "
               f"({len(prepared['y_test'])} клиентов, индексы из data/split_indices.json; "
               f"набор с вкладки «Данные» здесь не используется).")
    path = ev.save_comparison(table, output_path("сравнение_моделей.csv"))
    roc_figure = lift = lift_figure = None
    if entries:
        # ROC-кривые всех моделей; охват ушедших — для модели с наибольшим ROC-AUC,
        # потому что охват зависит только от того, как модель ранжирует клиентов по риску
        curves, best_auc, best_entry = {}, -1.0, None
        for name, loaded in entries:
            probabilities = loaded.predict_proba(prepared["X_test"])
            auc = ev.compute_metrics(prepared["y_test"], probabilities)["roc_auc"]
            curves[name] = (*ev.roc_points(prepared["y_test"], probabilities), auc)
            if best_entry is None or auc > best_auc:
                best_auc, best_entry = auc, (name, probabilities)
        roc_figure = viz.plot_roc_curves(curves)
        lift = ev.lift_table(prepared["y_test"], best_entry[1])
        lift_figure = viz.plot_lift(lift, f"Охват ушедших: {best_entry[0]} (наибольший ROC-AUC)")
        standard_rows = table.iloc[1:len(entries) + 1]
        best = standard_rows.sort_values("F1 (ушёл)", ascending=False).iloc[0]
        summary += (f" Лучшая модель по главной метрике F1 (ушёл): **{best['Модель']}** "
                    f"(F1 = {best['F1 (ушёл)']:.3f}). Охват ушедших рассчитан для модели с наибольшим "
                    f"ROC-AUC — **{best_entry[0]}** (ROC-AUC = {best_auc:.3f}), так как охват зависит "
                    f"от ранжирования клиентов по риску: если обзвонить 20% клиентов с наибольшим риском, "
                    f"банк охватит **{lift['Охват ушедших, %'].iloc[1]:.0f}%** всех уходящих клиентов.")
    summary += f" Таблица сохранена в файл **{path.name}**."
    if notes:
        warn(" ".join(notes))
        summary += "\n\n**Внимание.** " + " ".join(notes)
    return table, figure, str(path), summary, roc_figure, lift, lift_figure


def build_comparison_tab(state: gr.State):
    """Вкладка «Сравнение»: метрики нескольких моделей, таблица и диаграмма."""
    with gr.Tab("Сравнение"):
        gr.Markdown("### Сравнение моделей на тестовой выборке стандартного набора BankChurners")
        builtin = gr.CheckboxGroup(list(BUILTIN_MODELS), value=list(BUILTIN_MODELS),
                                   label="Модели из репозитория")
        uploaded = gr.File(label="Дополнительные файлы моделей (.pt, .joblib)", file_count="multiple",
                           file_types=[".pt", ".joblib"], type="filepath")
        include_current = gr.Checkbox(value=False, label="Добавить текущую модель (обученную или загруженную)")
        compare_button = gr.Button("Сравнить модели", variant="primary")
        summary = gr.Markdown()
        table = gr.Dataframe(label="Метрики на тестовой выборке", interactive=False, wrap=False)
        plot = gr.Plot(label="Диаграмма сравнения")
        file = gr.File(label="Скачать таблицу сравнения (CSV)", interactive=False)
        with gr.Row():
            roc_plot = gr.Plot(label="ROC-кривые")
            lift_plot = gr.Plot(label="Охват ушедших клиентов")
        lift_table = gr.Dataframe(label="Группы риска лучшей модели (по 10% клиентов)", interactive=False)
        compare_button.click(on_compare, [builtin, uploaded, include_current, state],
                             [table, plot, file, summary, roc_plot, lift_table, lift_plot])


def build_help_tab():
    """Вкладка «О сервисе»: краткая справка и сведения об авторе."""
    with gr.Tab("О сервисе"):
        gr.Markdown(f"""
### Порядок работы
1. **Данные** — загрузите набор по ссылке, локальную копию или свой CSV-файл.
2. **Обучение** — выберите модель, число эпох и скорость обучения, нажмите «Обучить», сохраните модель.
3. **Модель** — либо загрузите готовую модель из файла `.pt` или `.joblib`.
4. **Прогноз** — введите данные клиента или загрузите список клиентов и скачайте результат.
5. **Сравнение** — сравните модели на тестовой выборке и сохраните таблицу.

### О сервисе
* Назначение: поддержка решений по удержанию держателей кредитных карт.
* Данные: открытый учебный набор Credit Card Customers (BankChurners), Kaggle, лицензия CC0.
* Модели: нейросеть MLP (PyTorch) и градиентный бустинг (scikit-learn).
* Автор: {AUTHOR}. Тема ВКР: «{THESIS_TOPIC}».
""")


def build_interface() -> gr.Blocks:
    """Собирает интерфейс приложения из вкладок."""
    with gr.Blocks(title=APP_TITLE) as demo:
        state = gr.State(AppState)
        gr.Markdown(f"# {APP_TITLE}\n"
                    "Прототип для процесса удержания держателей кредитных карт "
                    "розничного бизнеса ПАО «Банк ПСБ». Данные — открытый учебный набор BankChurners.")
        with gr.Tabs():
            build_data_tab(state)
            build_training_tab(state)
            build_model_tab(state)
            build_prediction_tab(state)
            build_comparison_tab(state)
            build_help_tab()
        gr.Markdown(f"---\nАвтор: {AUTHOR}. Тема ВКР: «{THESIS_TOPIC}».")
    return demo


def launch(**kwargs):
    """Запускает веб-приложение (по умолчанию на http://127.0.0.1:7860)."""
    demo = build_interface()
    # В подвале оставляем только переведённые ссылки; служебная ссылка «Runs»
    # не переводится на русский и пользователю не нужна (БР-05)
    kwargs.setdefault("footer_links", ["api", "gradio", "settings"])
    demo.launch(head=FORCE_RUSSIAN_HEAD, css=RUSSIAN_TOAST_CSS, **kwargs)
