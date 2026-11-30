# RAG по финансовой отчетности

## Результаты на test

| Вопросов | context_recall | context_precision | answer_correctness | Среднее время, с |
| ---: | ---: | ---: | ---: | ---: |
| 141 | 0.8258 | 0.7435 | 0.9149 | 2.6648 |

Принято 129 из 141 ответов. Агент запускал дополнительный поиск в 13 вопросах. [Итоговый Excel](test_results.xlsx) · [Эксперимент LangSmith с трассами и метриками](https://smith.langchain.com/public/770aac69-a24e-44c6-a1e6-735d6b4bf9f3/d)

## Установка и проверка

Понадобится Python 3.11

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

В `.env` вписать ключи `LLM_API_KEY` для генерации и судьи и `EMB_KEY` для эмбеддингов. Готовый индекс входит в репозиторий. Для eval достаточно файлов `artifacts/pages.jsonl` и `artifacts/embeddings.npy`.

```bash
python -m eval.evaluator_excel data/test.jsonl --output test_results_recheck.xlsx
```

## Как работает RAG

[Парсер](rag/parse_pdfs.py) извлекает из PDF текст и строки таблиц с помощью PyMuPDF. При необходимости [OCR](rag/ocr_pages.py) распознает сканы через Qwen3-VL-8B-Instruct. Индекс хранит текст каждой страницы, идентификатор отчета и номер страницы PDF.

[Поиск](rag/retriever.py) объединяет векторное сходство и BM25 с учетом банка, года и периода. DeepSeek Flash формирует ответ со ссылками на страницы. Если данных недостаточно, [агент](rag/agent.py) сам формулирует дополнительные запросы. Доступно до двух раундов дополнительного поиска.

## LangSmith


```bash
python -m eval.evaluator_langsmith data/test.jsonl --dataset hse-rag-test --output test_results_langsmith.xlsx
```


## Пересборка индекса

Для обычной проверки достаточно готового индекса. Для пересборки нужен GPU для OCR и архив `data/reports.zip`.

```bash
python -m zipfile -e data/reports.zip data/reports
python -m rag.parse_pdfs
python -m venv .venv-ocr
.venv-ocr/bin/python -m pip install -r requirements-ocr.txt
CUDA_VISIBLE_DEVICES=0 .venv-ocr/bin/python -m rag.ocr_pages
.venv-ocr/bin/python -m rag.ocr_pages --merge
python -m rag.build_index
```

[Исходное задание и критерии оценки](https://github.com/polIINNa/hse_rag_homework#критерии-оценки)
