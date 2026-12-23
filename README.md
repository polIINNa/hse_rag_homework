# RAG по финансовой отчётности

RAG обрабатывает 55 финансовых отчётов. PyMuPDF извлекает текст по координатам, чтобы сохранить порядок строк и столбцов в таблицах. Страницы с неполным текстовым слоем распознаёт Tesseract с русским и английским языками. Индекс хранит `doc_id`, номер страницы PDF и эмбеддинги фрагментов страницы.

Поиск объединяет три ранжирования. FastEmbed считает векторную близость фрагментов с помощью многоязычного MiniLM. Scikit-learn считает близость по TF-IDF на основе слов со стеммингом и символьных n-грамм. При итоговом ранжировании учитываются организация, год и период отчёта. Для вопросов о нескольких банках поиск включает кандидатов по каждой названной организации.

Агент читает страницы и решает, достаточно ли данных для ответа. Если данных не хватает, он формулирует новые запросы и получает дополнительные страницы. Допускается до двух дополнительных поисков. Результат содержит ответ и номера страниц, которые агент указал в качестве источников.

## Установка

Понадобятся Python 3.11 или 3.12 и Tesseract с языковыми данными `rus` и `eng`. На macOS языковые данные доступны в пакете `tesseract-lang`, на Ubuntu в `tesseract-ocr-rus` и `tesseract-ocr-eng`. Список доступных языков показывает `tesseract --list-langs`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Скачайте [архив PDF](https://media.githubusercontent.com/media/polIINNa/hse_rag_homework/main/data/reports.zip), если в `data/reports.zip` остался только указатель Git LFS. Из корня репозитория распакуйте архив и постройте индекс. Для воспроизводимого OCR используйте языковые данные Tesseract Fast 4.1.0. При первом запуске FastEmbed скачает модель MiniLM.

```bash
python -m zipfile -e data/reports.zip data/reports
mkdir -p index/tessdata
curl -fLsS https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/rus.traineddata -o index/tessdata/rus.traineddata
curl -fLsS https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/eng.traineddata -o index/tessdata/eng.traineddata
TESSDATA_PREFIX="$PWD/index/tessdata" python -m financial_rag.corpus
```

## Оценка на test

Запишите выданный преподавателем `LLM_API_KEY` в `.env` по образцу `.env.example`. Для прогона агент получает только вопрос. После ответа скрипт вычисляет `context_recall` и `context_precision` по размеченным страницам. Штатный `score_answer` определяет `answer_correctness`. В `time` входит поиск и генерация, время работы судьи измеряется за пределами этой метрики.

```bash
python -m eval.evaluator_excel data/test.jsonl --output test_results.xlsx --checkpoint outputs/test-progress.jsonl
```

В Excel будут четыре средних по всем вопросам и результаты по каждому вопросу. Повторите ту же команду с тем же файлом checkpoint, чтобы продолжить прерванный прогон.

Итоговые средние по 141 вопросу и файл `test_results.xlsx` ожидают прогона с `LLM_API_KEY`.

## Проверка поиска без ключа

Команда измеряет полноту и точность первых 24 страниц-кандидатов и время их поиска. Для итоговых метрик контекста используются страницы, которые агент процитировал в ответе.

Поиск на 141 вопросе test нашёл 92,57% эталонных страниц в первых 24 кандидатах. Средняя точность списка кандидатов составила 5,64%, среднее время поиска — 0,028 с после загрузки индекса. Эта проверка не вызывает модель и не измеряет качество или полное время ответа.

```bash
python -m eval.retrieval_only data/test.jsonl
```

## LangSmith

Добавьте в `.env` ключ `LANGSMITH_API_KEY` и при необходимости региональный `LANGSMITH_ENDPOINT`. Эта команда создаёт эксперимент с вложенными трассами поиска и решений агента, вычисляет метрики и записывает Excel из того же прогона.

```bash
python -m eval.evaluator_langsmith financial-rag-test --dataset-path data/test.jsonl --output test_results.xlsx
```

Флаг `--share` публикует ссылку на датасет с экспериментом, которой можно поделиться с преподавателем.
