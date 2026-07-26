import os
from dotenv import load_dotenv
from datasets import load_dataset
from tqdm.notebook import tqdm
from pricer.parser import parse
import numpy as np
import random
import json
from pricer.items import Item
# from pricer.parser import parse
from huggingface_hub import InferenceClient
load_dotenv(override=True)

from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

MODEL = "qwen2.5:7b"

dataset = load_dataset("McAuley-Lab/Amazon-Reviews-2023", "raw_meta_Appliances", split="full", trust_remote_code=True)

print(f"Number of Appliances: {len(dataset):,}")
# with open("amazon.json", "w", encoding="utf-8") as f:
#     json.dump(dataset[6], f, indent=4)
max_price = 0
max_item = None

for datapoint in dataset:
    try:
        price = float(datapoint["price"])
        if price > max_price:
            max_item = datapoint
            max_price = price
    except ValueError:
        pass
# with open("max-amazon.json", "w", encoding="utf-8") as f:
#     json.dump(max_item, f, indent=4)
print(f"The most expensive item is {max_item['title']} and it costs {max_price:,.2f}")

# Load into Item objects if they have a price range $1-$1000 and enough details

items = [parse(datapoint, "Appliances") for datapoint in dataset]
items = [item for item in items if item is not None]
# with open("all-amazon.json", "w", encoding="utf-8") as f:
#     json.dump([item.__dict__ for item in items if item is not None], f, indent=4)
print(f"There are {len(items):,} items from {len(dataset):,} datapoints")

prices = [item.price for item in items]
lengths = [len(item.full) for item in items]
# with open("price-amazon.json", "w", encoding="utf-8") as f:
#     json.dump(prices, f, indent=4)
# with open("length-amazon.json", "w", encoding="utf-8") as f:
#     json.dump([item.full for item in items], f, indent=4)
# import matplotlib.pyplot as plt

# plt.hist(prices)
# plt.show()
# train, val, test = Item.from_hub(dataset)

# items = train + val + test

# print(f"Loaded {len(items):,} items")
# print(items[0])

SYSTEM_PROMPT ="""Create a concise description of a product. Respond only in this format. Do not include part numbers.
Title: Rewritten short precise title
Category: eg Electronics
Brand: Brand name
Description: 1 sentence description
Details: 1 sentence on features"""

messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": items[0].full}]
# response = client.chat.completions.create(
#         model=MODEL,
#         messages=messages,
#         temperature=0.4,
#         max_tokens=700,
#     )

# print(response.choices[0].message.content)
# print()
# print(f"Input tokens: {response.usage.prompt_tokens}")
# print(f"Output tokens: {response.usage.completion_tokens}")

def make_jsonl(item):
    body = {"model": MODEL, "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": item.full}], "reasoning_effort": "low"}
    line = {"custom_id": str(item.id), "method": "POST", "url": "/v1/chat/completions", "body": body}
    return json.dumps(line)
# print(
# make_jsonl(items[0])
# )

def make_file(start, end, filename):
    batch_file = filename
    with open(batch_file, "w", encoding="utf-8") as f:
        for i in range(start, end):
            f.write(make_jsonl(items[i]))
            f.write("\n")
# make_file(0, 100, "jsonl/0_100.jsonl")

results = []
with open("jsonl/0_100.jsonl", "r", encoding="utf-8") as f: 
     for line in f: request = json.loads(line)
     # print(request)
     # print(request["body"]["messages"]) 
     response = client.chat.completions.create( 
                                               model=MODEL, 
                                               messages=request["body"]["messages"],
                                               temperature=0.4,
                                               max_tokens=700, ) 
     results.append({
         "custom_id": request["custom_id"],
         "response": response.choices[0].message.content 
         })
     
     with open("jsonl/batch_results.jsonl", "w", encoding="utf-8") as f:
         for result in results: 
            f.write(json.dumps(result)) 
            f.write("\n")