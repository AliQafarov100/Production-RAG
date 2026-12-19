import json
from pathlib import Path


def load_dataset(path: str | Path) -> dict:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError("There is no such directory")

    with path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    required_fields = {"documents", "queries"}

    if not required_fields.issubset(dataset):
        raise ValueError("Dataset must contain documents and queries.")
    
    if not dataset["documents"]:
        raise ValueError("Dataset contains no documents.")

    if not dataset["queries"]:
        raise ValueError("Dataset contains no queries.")

    return dataset