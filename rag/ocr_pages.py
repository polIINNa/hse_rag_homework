"""OCR страниц без текстового слоя (сканы) с помощью VLM Qwen3-VL-8B-Instruct (transformers).

Нужен GPU и отдельное окружение (см. README). Страницы с low_text=True из
artifacts/pages_text.jsonl рендерятся в картинки и распознаются в текст,
таблицы — в Markdown. Можно делить работу между GPU по шардам:

    CUDA_VISIBLE_DEVICES=1 python -m rag.ocr_pages --shard 0 --num-shards 4 &
    ...
    CUDA_VISIBLE_DEVICES=4 python -m rag.ocr_pages --shard 3 --num-shards 4 &
    wait && python -m rag.ocr_pages --merge

Результат: artifacts/pages_ocr.jsonl.
"""

import argparse
import json
import re
import time

import pymupdf

from rag.config import ARTIFACTS_DIR, PAGES_OCR_PATH, PAGES_TEXT_PATH, REPORTS_DIR
from rag.documents import load_documents

PARTS_DIR = ARTIFACTS_DIR / "ocr_parts"

PROMPT = (
    "Это страница финансовой отчётности банка. Распознай весь текст страницы дословно, "
    "в естественном порядке чтения. Таблицы оформи в Markdown: одна строка таблицы — одна строка текста, "
    "ячейки разделяй символом |, сохраняй заголовки столбцов (даты, периоды) и единицы измерения. "
    "Числа переписывай точно как на изображении: пробелы между разрядами, десятичные запятые, "
    "скобки у отрицательных значений, прочерки. Ничего не добавляй, не пересказывай и не комментируй. "
    "Если на странице нет текста, ответь пустой строкой."
)


def load_targets():
    with PAGES_TEXT_PATH.open(encoding="utf-8") as source:
        return [item for item in map(json.loads, source) if item["low_text"]]


def render(pdf, page_number, dpi):
    from PIL import Image

    pixmap = pdf[page_number - 1].get_pixmap(dpi=dpi)
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def clean_output(text):
    """Снять обёртку ```, выкинуть пустые строки таблиц и зацикленные повторы строк."""
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[ \t]{2,}", " ", line).rstrip()
        if re.fullmatch(r"[\s|:\-]*", line):  # пустая строка или строка только из | и -
            continue
        if len(lines) >= 2 and line == lines[-1] == lines[-2]:
            continue
        lines.append(line)
    return "\n".join(lines)


def run_shard(args):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    targets = load_targets()[args.shard :: args.num_shards]
    if args.limit:
        targets = targets[: args.limit]
    print(f"Шард {args.shard}/{args.num_shards}: страниц для OCR {len(targets)}", flush=True)

    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    documents = load_documents()
    pdfs = {}
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    part_path = PARTS_DIR / f"part_{args.shard}.jsonl"
    done = set()
    if part_path.exists():
        with part_path.open(encoding="utf-8") as source:
            done = {(item["doc_id"], item["page"]) for item in map(json.loads, source)}
    targets = [item for item in targets if (item["doc_id"], item["page"]) not in done]

    started = time.time()
    with part_path.open("a", encoding="utf-8") as out:
        for start in range(0, len(targets), args.batch_size):
            batch = targets[start : start + args.batch_size]
            conversations = []
            for item in batch:
                doc_id = item["doc_id"]
                if doc_id not in pdfs:
                    pdfs[doc_id] = pymupdf.open(REPORTS_DIR / documents[doc_id]["path"])
                conversations.append([{
                    "role": "user",
                    "content": [
                        {"type": "image", "image": render(pdfs[doc_id], item["page"], args.dpi)},
                        {"type": "text", "text": PROMPT},
                    ],
                }])
            inputs = processor.apply_chat_template(
                conversations, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt", padding=True,
            ).to(model.device)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, max_new_tokens=args.max_tokens, do_sample=False, repetition_penalty=1.05,
                )
            new_tokens = generated[:, inputs["input_ids"].shape[1]:]
            texts = processor.batch_decode(new_tokens, skip_special_tokens=True)
            for item, text, tokens in zip(batch, texts, new_tokens):
                truncated = bool((tokens != processor.tokenizer.pad_token_id).sum() >= args.max_tokens)
                out.write(json.dumps({
                    "doc_id": item["doc_id"], "page": item["page"], "text": clean_output(text),
                    "truncated": truncated, "model": args.model,
                }, ensure_ascii=False) + "\n")
            out.flush()
            processed = start + len(batch)
            elapsed = time.time() - started
            print(f"  {processed}/{len(targets)} за {elapsed:.0f} c", flush=True)


def merge():
    pages = {}
    for part in sorted(PARTS_DIR.glob("part_*.jsonl")):
        with part.open(encoding="utf-8") as source:
            for item in map(json.loads, source):
                item["text"] = clean_output(item["text"])
                pages[(item["doc_id"], item["page"])] = item
    targets = load_targets()
    missing = [t for t in targets if (t["doc_id"], t["page"]) not in pages]
    order = {doc_id: i for i, doc_id in enumerate(load_documents())}
    with PAGES_OCR_PATH.open("w", encoding="utf-8") as out:
        for key in sorted(pages, key=lambda k: (order[k[0]], k[1])):
            out.write(json.dumps(pages[key], ensure_ascii=False) + "\n")
    print(f"OCR: {len(pages)} страниц -> {PAGES_OCR_PATH}; не распознано: {len(missing)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--dpi", type=int, default=170)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="Только первые N страниц шарда (для отладки)")
    parser.add_argument("--merge", action="store_true", help="Собрать шарды в artifacts/pages_ocr.jsonl")
    args = parser.parse_args()
    if args.merge:
        merge()
    else:
        run_shard(args)


if __name__ == "__main__":
    main()
