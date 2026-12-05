# -*- coding: utf-8 -*-
"""Тесты командной строки src/cli.py."""

import pandas as pd

from src import cli
from src.data import PROJECT_ROOT


def test_cli_info(capsys):
    """Команда info печатает сведения о модели."""
    assert cli.main(["info", str(PROJECT_ROOT / "model3.joblib")]) == 0
    assert "градиентный бустинг" in capsys.readouterr().out


def test_cli_predict(tmp_path, clients_csv):
    """Команда predict сохраняет файл с вероятностями и решениями."""
    output = tmp_path / "out.csv"
    assert cli.main(["predict", str(PROJECT_ROOT / "model2.pt"), str(clients_csv), "-o", str(output)]) == 0
    result = pd.read_csv(output)
    assert len(result) == 15 and "Вероятность ухода" in result.columns


def test_cli_train_gb(tmp_path, capsys):
    """Команда train обучает бустинг и сохраняет его в файл."""
    output = tmp_path / "gb.joblib"
    assert cli.main(["train", "gb", "--epochs", "30", "-o", str(output)]) == 0
    assert output.exists() and "Доля верных ответов" in capsys.readouterr().out


def test_cli_bad_model_file(tmp_path, capsys):
    """Повреждённый файл модели → код 2 и сообщение на русском без трассировки."""
    broken = tmp_path / "broken.pt"
    broken.write_bytes(b"not a model")
    assert cli.main(["info", str(broken)]) == 2
    assert "повреждён" in capsys.readouterr().err
