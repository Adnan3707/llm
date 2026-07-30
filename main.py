import random
import pandas as pd
import numpy as np
import json
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import HashingVectorizer
from pricer.evaluator import evaluate
from pricer.items import Item
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import torch.optim as optim
LITE_MODE = True
username = "ed-donner"
dataset = f"{username}/items_lite" if LITE_MODE else f"{username}/items_full"

train, val, test = Item.from_hub(dataset)

from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

MODEL = "qwen2.5:7b"
def messages_for(item):
    message = f"Estimate the price of this product. Respond with the price, no explanation\n\n{item.summary}"
    return [{"role": "user", "content": message}]
# The function for gpt-4.1-nano

def gpt_4__1_nano(item):
    response = client.chat.completions.create( 
                                                model=MODEL, 
                                                messages=messages_for(item),
                                                temperature=0.4,
                                                max_tokens=700, ) 
    return response.choices[0].message.content 
print(gpt_4__1_nano(test[0]))

evaluate(gpt_4__1_nano, test)