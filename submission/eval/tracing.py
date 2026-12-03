import os
from contextlib import contextmanager
from datetime import datetime, timezone
from uuid import NAMESPACE_URL, uuid4, uuid5

from langsmith import Client, trace, tracing_context


class Experiment:
    def __init__(self, items, dataset_name, metadata, previous=None):
        if not os.getenv("LANGSMITH_API_KEY"):
            raise ValueError("Для эксперимента добавьте LANGSMITH_API_KEY в .env.")
        self.client = Client()
        if self.client.has_dataset(dataset_name=dataset_name):
            dataset = self.client.read_dataset(dataset_name=dataset_name)
        else:
            dataset = self.client.create_dataset(dataset_name, description="Вопросы по финансовой отчётности, HSE RAG homework")
        self.example_ids = {item["question_id"]: uuid5(NAMESPACE_URL, f"{dataset.id}/{item['question_id']}") for item in items}
        existing = {str(example.id) for example in self.client.list_examples(dataset_id=dataset.id)}
        missing = [item for item in items if str(self.example_ids[item["question_id"]]) not in existing]
        if missing:
            self.client.create_examples(
                inputs=[{"question": item["question"]} for item in missing],
                outputs=[{"gold_answer": item["gold_answer"], "gold_context": item["gold_context"]} for item in missing],
                ids=[self.example_ids[item["question_id"]] for item in missing],
                metadata=[{"question_id": item["question_id"]} for item in missing], dataset_id=dataset.id,
            )
        if previous:
            self.project = self.client.read_project(project_id=previous["project_id"])
        else:
            name = f"financial-rag-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{str(uuid4())[:6]}"
            self.project = self.client.create_project(name, reference_dataset_id=dataset.id, metadata=metadata)
        self.state = {"project_id": str(self.project.id), "dataset_id": str(dataset.id), "experiment_url": self.project.url}

    @contextmanager
    def question(self, item):
        with tracing_context(enabled=True, project_name=self.project.name, client=self.client):
            with trace(
                "question", inputs={"question": item["question"]},
                reference_example_id=self.example_ids[item["question_id"]],
                project_name=self.project.name, client=self.client,
                metadata={"question_id": item["question_id"]},
            ) as run:
                yield run

    def feedback(self, run_id, scores, reason):
        for key, value in scores.items():
            self.client.create_feedback(
                run_id=run_id, trace_id=run_id, key=key, score=value,
                comment=reason if key == "answer_correctness" else None,
                feedback_id=uuid5(NAMESPACE_URL, f"{run_id}/{key}"),
            )

    def finish(self, averages):
        self.client.flush()
        self.client.update_project(self.project.id, end_time=datetime.now(timezone.utc))
        return self.state["experiment_url"]
