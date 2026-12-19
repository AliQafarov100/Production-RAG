from pathlib import Path
from time import perf_counter
from statistics import mean

from src.evaluation.dataset import load_dataset
from src.evaluation.evaluator import evaluate_retrieval
from src.retrieval.dense_search import dense_search


def run_evaluation(dataset_path: str | Path, collection_name: str, top_k: int = 10, metrics: list[str] | None = None) -> dict:
    dataset= load_dataset(dataset_path)

    results = {}
    latencies = []

    for query in dataset["queries"]:
        query_id = query["query_id"]
        query_text = query["query"]

        start_time = perf_counter()

        points = dense_search(
            query=query_text, 
            collection_name=collection_name, 
            top_k=top_k
        )

        latency = (perf_counter() - start_time) * 1000
        latencies.append(latency)

        document_scores = {}

        for point in points:
            payload = point.payload or {}
            document_id = payload.get("document_id")

            document_scores[document_id] = max(
                document_scores.get(document_id, float('-inf')),
                point.score
            )

        results[query_id] = document_scores

    scores = evaluate_retrieval(
        dataset=dataset, 
        results=results, 
        metrics=metrics
    )

    return {
        "metrics": scores,
        "average_latency_ms": mean(latencies),
        "per_query_latency_ms": latencies,
        "retrieval_results": results,
    }

