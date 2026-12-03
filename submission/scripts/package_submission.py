import json
import math
import re
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openpyxl import load_workbook

from eval.report import COLUMNS
from eval.eval_functions import score_context
from rag.config import ROOT


def package_submission():
    report = ROOT / "results/test_results.xlsx"
    if not report.exists():
        raise FileNotFoundError("Сначала завершите полный test и создайте results/test_results.xlsx.")
    book = load_workbook(report, read_only=True, data_only=True)
    sheet = book["По вопросам"]
    if sheet.max_row != 142 or tuple(cell.value for cell in next(sheet.rows)) != COLUMNS:
        raise ValueError("В итоговом Excel должны быть 141 вопрос и десять колонок из задания.")
    rows = [dict(zip(COLUMNS, values)) for values in sheet.iter_rows(min_row=2, values_only=True)]
    book.close()
    expected = [json.loads(line) for line in (ROOT / "data/test.jsonl").read_text().splitlines() if line.strip()]
    summary = json.loads(report.with_suffix(".summary.json").read_text())
    if [row["question_id"] for row in rows] != [item["question_id"] for item in expected]:
        raise ValueError("Список вопросов в Excel не совпадает с полным test.")
    for row, item in zip(rows, expected):
        if row["question"] != item["question"] or row["gold_answer"] != item["gold_answer"] or json.loads(row["gold_context"]) != item["gold_context"]:
            raise ValueError(f"Изменилась исходная разметка: {item['question_id']}")
        metrics = score_context(item["gold_context"], json.loads(row["context"]))
        if any(not math.isclose(row[key], value, abs_tol=1e-12) for key, value in metrics.items()):
            raise ValueError("Метрики контекста не совпадают с найденными страницами.")
        if row["answer_correctness"] not in (0, 1) or not row["answer"] or not math.isfinite(row["time"]) or row["time"] <= 0:
            raise ValueError("В Excel есть незавершённая или некорректная строка.")
    for key, value in summary["metrics"].items():
        actual = sum(row[key] for row in rows) / len(rows)
        if not math.isclose(actual, value, abs_tol=1e-12):
            raise ValueError(f"Среднее {key} в Excel и JSON различается.")
        match = re.search(rf"\| {key} \| ([0-9.]+) \|", (ROOT / "README.md").read_text())
        if not match or not math.isclose(float(match.group(1)), value, abs_tol=1e-6):
            raise ValueError(f"Среднее {key} не обновлено в README.")
    from eval.evaluator_excel import run_signature

    signature = summary["signature"]
    current = run_signature(ROOT / "data/test.jsonl", expected, signature["mode"], signature["langsmith"])
    if current != signature:
        raise ValueError("Код, индекс или данные изменились после итогового прогона.")
    files = [ROOT / name for name in (
        "README.md", "ASSIGNMENT.md", "SUBMISSION.md", "requirements.txt", "requirements-lock.txt",
        ".gitignore", ".env.example", "run_homework.ipynb", "results/test_results.xlsx", "results/test_results.summary.json",
        "data/documents.jsonl", "data/train.jsonl", "data/test.jsonl",
    )]
    for folder in ("rag", "eval", "scripts", "tests"):
        files.extend(sorted((ROOT / folder).glob("*.py")))
    destination = ROOT / "submission"
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir()
    archive_path = ROOT / "submission.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for source in files:
            relative = source.relative_to(ROOT)
            if not source.is_file():
                raise FileNotFoundError(str(relative))
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            archive.write(source, str(relative))
    print(f"Файлы для загрузки: {destination}")
    print(f"Архив для Colab: {archive_path}")
    return archive_path


if __name__ == "__main__":
    package_submission()
