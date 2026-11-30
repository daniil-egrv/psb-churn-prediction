# -*- coding: utf-8 -*-
"""
Подсчёт логических строк собственного кода проекта.

Учитываются только строки алгоритмического кода Python в папках src/, tests/,
tools/, файле main.py и кодовых ячейках research.ipynb. Не учитываются:
пустые строки, строки комментариев, строки документации (docstring),
строки только из закрывающих скобок и разметка (Markdown, JSON, CSV).

Запуск: python tools/count_loc.py
"""

import ast
import io
import json
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Строки, состоящие только из управляющих символов (скобки, запятые, двоеточия)
PUNCTUATION_ONLY = set("()[]{},:;")


def docstring_lines(source: str) -> set:
    """Номера строк, занятых строками документации модулей, классов и функций."""
    lines = set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return lines
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                lines.update(range(body[0].lineno, body[0].end_lineno + 1))
    return lines


def code_lines(source: str) -> int:
    """Число логических строк кода в тексте программы на Python."""
    skip = docstring_lines(source)
    counted = set()
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return 0
    ignored = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
               tokenize.DEDENT, tokenize.ENDMARKER}
    meaningful = {}
    for tok in tokens:
        if tok.type in ignored:
            continue
        for line in range(tok.start[0], tok.end[0] + 1):
            meaningful.setdefault(line, []).append(tok.string)
    for line, parts in meaningful.items():
        if line in skip:
            continue
        if all(set(p) <= PUNCTUATION_ONLY for p in parts):
            continue
        counted.add(line)
    return len(counted)


def notebook_sources(path: Path) -> list:
    """Тексты кодовых ячеек тетради Jupyter (магические команды «%» пропускаются)."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    sources = []
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") == "code":
            text = "".join(cell.get("source", []))
            sources.append("\n".join(l for l in text.splitlines() if not l.lstrip().startswith("%")))
    return sources


def main() -> int:
    """Печатает число логических строк по файлам и итог."""
    files = [ROOT / "main.py"] + sorted((ROOT / "src").glob("*.py")) \
        + sorted((ROOT / "tests").glob("*.py")) + sorted((ROOT / "tools").glob("*.py"))
    total = 0
    for path in files:
        n = code_lines(path.read_text(encoding="utf-8"))
        total += n
        print(f"{path.relative_to(ROOT)!s:40} {n:5d}")
    nb = ROOT / "research.ipynb"
    n = sum(code_lines(src) for src in notebook_sources(nb))
    total += n
    print(f"{nb.name:40} {n:5d}")
    print(f"{'ИТОГО логических строк':40} {total:5d}")
    return total


if __name__ == "__main__":
    sys.exit(0 if main() >= 2000 else 1)
