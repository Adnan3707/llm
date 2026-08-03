from datasets import load_dataset
import json
qa_dataset = load_dataset("rajpurkar/squad_v2")

serializable = {
    split: dataset.to_list()
    for split, dataset in qa_dataset.items()
}

with open("qa_dataset.json", "w", encoding="utf-8") as f:
    json.dump(serializable, f, indent=2)