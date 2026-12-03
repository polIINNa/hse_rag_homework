import json
import math
import re
from pathlib import Path
from statistics import mean

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.table import Table, TableStyleInfo

METRICS = ("context_recall", "context_precision", "answer_correctness", "time")
COLUMNS = ("question_id", "question", "gold_context", "gold_answer", "context", "answer", *METRICS)


def summarize(rows):
    if not rows:
        raise ValueError("В отчёте нет вопросов.")
    return {key: mean(row[key] for row in rows) for key in METRICS}


def save_report(rows, output_path, metadata=None):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    averages = summarize(rows)
    book = Workbook()
    summary = book.active
    summary.title = "Итоги"
    summary.append(["Метрика", "Среднее по вопросам"])
    for key in METRICS:
        summary.append([key, averages[key]])
    summary.append(["Количество вопросов", len(rows)])
    summary.column_dimensions["A"].width = 27
    summary.column_dimensions["B"].width = 62
    for row in summary.iter_rows(min_row=2, max_row=5, min_col=2):
        row[0].number_format = "0.0000"
    summary["B6"].number_format = "0"
    if metadata:
        summary.append([])
        for key in ("dataset", "mode", "model", "embedding_model", "experiment_url"):
            if metadata.get(key):
                summary.append([key, str(metadata[key])])
    details = book.create_sheet("По вопросам")
    details.append(COLUMNS)
    for item in rows:
        details.append([json.dumps(item[key], ensure_ascii=False) if isinstance(item[key], (list, dict)) else item[key] for key in COLUMNS])
        for cell in details[details.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    for col, width in zip("ABCDEFGHIJ", (25, 66, 38, 62, 38, 70, 19, 20, 23, 15)):
        details.column_dimensions[col].width = width
    for row in details.iter_rows(min_row=2, min_col=7):
        for cell in row:
            cell.number_format = "0.0000" if cell.column != 9 else "0"
    for row in range(2, details.max_row + 1):
        lines = max(sum(max(1, math.ceil(len(part) / (details.column_dimensions[cell.column_letter].width * 0.9))) for part in str(cell.value).splitlines()) for cell in details[row])
        details.row_dimensions[row].height = min(409, max(48, lines * 15 + 8))
    details.freeze_panes = "C2"
    details.auto_filter.ref = details.dimensions
    table = Table(displayName="RagResults", ref=details.dimensions)
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    details.add_table(table)
    for sheet in (summary, details):
        sheet.sheet_view.showGridLines = False
        sheet.row_dimensions[1].height = 30
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="24435B")
            cell.font = Font(color="FFFFFF", bold=True)
            cell.alignment = Alignment(vertical="center", wrap_text=True)
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.font = Font(name="Calibri", size=11)
                if isinstance(cell.value, str):
                    cell.data_type = "s"
    for row in range(8, summary.max_row + 1):
        summary.cell(row, 2).alignment = Alignment(vertical="top", wrap_text=True)
        summary.row_dimensions[row].height = max(30, 15 * math.ceil(len(str(summary.cell(row, 2).value)) / 55))
    temporary = output_path.with_suffix(".tmp.xlsx")
    book.save(temporary)
    temporary.replace(output_path)
    return averages


def update_readme(path, averages, count, experiment_url=None):
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    lines = ["<!-- TEST_RESULTS_START -->", f"Итоговый прогон: **{count} вопросов** из `data/test.jsonl`.", "", "| Метрика | Среднее |", "| --- | ---: |"]
    lines.extend(f"| {key} | {averages[key]:.6f} |" for key in METRICS)
    if experiment_url:
        lines.extend(["", f"[Эксперимент LangSmith]({experiment_url})"])
    lines.append("<!-- TEST_RESULTS_END -->")
    pattern = r"<!-- TEST_RESULTS_START -->.*?<!-- TEST_RESULTS_END -->"
    if not re.search(pattern, text, flags=re.S):
        raise ValueError("В README отсутствует раздел TEST_RESULTS.")
    path.write_text(re.sub(pattern, "\n".join(lines), text, flags=re.S), encoding="utf-8")
