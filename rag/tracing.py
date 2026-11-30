"""Трассировка в LangSmith.

traceable — декоратор шагов RAG. Если пакет langsmith установлен, используется его traceable
(трассы отправляются, только когда трассировка включена: eval с флагом --langsmith или
LANGSMITH_TRACING=true); без пакета это пустой декоратор, и RAG работает как обычно.
"""

try:
    from langsmith import traceable as _langsmith_traceable
except ImportError:  # langsmith не обязателен для запуска RAG и evaluator_excel
    _langsmith_traceable = None


def _drop_self(inputs):
    return {key: value for key, value in inputs.items() if key != "self"}


def traceable(**kwargs):
    if _langsmith_traceable is None:
        return lambda function: function
    kwargs.setdefault("process_inputs", _drop_self)
    return _langsmith_traceable(**kwargs)


def add_run_metadata(values):
    """Дописать метаданные (например, расход токенов) в текущий шаг трассы, если он есть."""
    if _langsmith_traceable is None:
        return
    from langsmith.run_helpers import get_current_run_tree

    run = get_current_run_tree()
    if run is not None:
        run.add_metadata(values)


def ensure_dataset(client, name, items):
    """Датасет LangSmith из вопросов (inputs: question; outputs: gold_answer, gold_context).

    Повторно примеры не создаются: недостающие ищутся по metadata.question_id.
    """
    if client.has_dataset(dataset_name=name):
        dataset = client.read_dataset(dataset_name=name)
    else:
        dataset = client.create_dataset(name, description="RAG по финансовой отчётности банков: вопросы test с эталонами")
    existing = {example.metadata.get("question_id") for example in client.list_examples(dataset_id=dataset.id)}
    missing = [item for item in items if item["question_id"] not in existing]
    if missing:
        client.create_examples(dataset_id=dataset.id, examples=[{
            "inputs": {"question": item["question"]},
            "outputs": {"gold_answer": item["gold_answer"], "gold_context": item["gold_context"]},
            "metadata": {"question_id": item["question_id"]},
        } for item in missing])
    return dataset


class ExperimentLogger:
    """Эксперимент LangSmith на датасете: корневая трасса «RAG» на каждый вопрос (внутри — шаги поиска
    и вызовы LLM) и метрики context_recall, context_precision, answer_correctness, time как feedback.

    Имя эксперимента хранится в state_path, поэтому прерванный прогон продолжает тот же эксперимент.
    """

    def __init__(self, dataset_name, items, state_path, resume=False, prefix="smirnov-agentic-rag", metadata=None):
        import json
        import time

        from langsmith import Client

        self.client = Client()
        self.state_path = state_path
        self.dataset = ensure_dataset(self.client, dataset_name, items)
        self.example_ids = {
            example.metadata.get("question_id"): example.id
            for example in self.client.list_examples(dataset_id=self.dataset.id)
        }
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        if state and (not resume or state.get("dataset") != dataset_name):
            print(f"Старый эксперимент {state.get('experiment')} не продолжается: начинаю новый", flush=True)
            state = {}
        if resume and not state:
            print("Внимание: прогон продолжается, но эксперимента LangSmith от него нет — "
                  "в новом эксперименте не будет уже оценённых вопросов", flush=True)
        self.name = state.get("experiment") or f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}"
        if not self.client.has_project(self.name):
            self.client.create_project(self.name, reference_dataset_id=self.dataset.id, metadata=metadata or {})
        state_path.write_text(json.dumps({"experiment": self.name, "dataset": dataset_name}), encoding="utf-8")

    def trace(self, item):
        from contextlib import ExitStack, contextmanager

        from langsmith import trace, tracing_context

        @contextmanager
        def scope():
            with ExitStack() as stack:
                stack.enter_context(tracing_context(enabled=True, project_name=self.name, client=self.client))
                yield stack.enter_context(trace(
                    "RAG", "chain", inputs={"question": item["question"]}, project_name=self.name,
                    reference_example_id=self.example_ids[item["question_id"]],
                    metadata={"question_id": item["question_id"]}, client=self.client,
                ))

        return scope()

    def end(self, run, prediction):
        run.end(outputs=dict(prediction))

    def feedback(self, run_id, scores, comment=None):
        for key, value in scores.items():
            self.client.create_feedback(run_id, key=key, score=value,
                                        comment=comment if key == "answer_correctness" else None)

    def finish(self):
        """Дождаться отправки трасс, отметить эксперимент завершённым, открыть публичный доступ к датасету
        с экспериментами; вернуть ссылку."""
        from datetime import datetime, timezone

        self.client.flush()
        project = self.client.read_project(project_name=self.name)
        self.client.update_project(project.id, end_time=datetime.now(timezone.utc))
        share = self.client.share_dataset(dataset_id=self.dataset.id)
        self.state_path.unlink(missing_ok=True)
        return share["url"] if isinstance(share, dict) else getattr(share, "url", None)
