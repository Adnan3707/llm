from datasets import load_dataset
import json

dataset = "Glint-Research/GCI_Bench"

ds = load_dataset(dataset)

print(ds)
print(ds.keys())
print(ds["test"][0])
with open("glint-Research.json", "w", encoding="utf-8") as f:
    json.dump(ds["test"].to_list(), f, indent=4, ensure_ascii=False)