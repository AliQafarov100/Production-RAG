from ranx import Qrels, Run, evaluate

def build_qrels(dataset: dict) -> Qrels:
    qrels = {}

    for query in dataset["queries"]:
        query_id = query["query_id"]

        qrels[query_id] = {
            document["document_id"]: document["relevance"]
            for document in dataset["documents"]
        }

    return Qrels(qrels)

def build_run(results: dict) -> Run:
    return Run(results)

def evaluate_retrieval(dataset: dict, results: dict, metrics: list[str] | None=None,):

    if metrics is None:
        metrics = [
            "recall@5",
            "recall@10",
            "mrr@10",
            "ndcq@10",
            "map@10"
        ]

    qrels = build_qrels(dataset=dataset)
    run = build_run(results=results)

    return evaluate(
        qrels=qrels, 
        run=run, 
        metrics=metrics,
    )
