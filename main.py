import os
from dotenv import load_dotenv
from datasets import load_dataset
from tqdm.notebook import tqdm
from pricer.parser import parse
import numpy as np
import random
import json
# from pricer.items import Item
# from pricer.parser import parse
load_dotenv(override=True)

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
with open("price-amazon.json", "w", encoding="utf-8") as f:
    json.dump(prices, f, indent=4)
with open("length-amazon.json", "w", encoding="utf-8") as f:
    json.dump([item.full for item in items], f, indent=4)
# import matplotlib.pyplot as plt

# plt.hist(prices)
# plt.show()