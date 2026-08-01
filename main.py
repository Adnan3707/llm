from dotenv import load_dotenv
import os
from huggingface_hub import login
from pricer.evaluator import evaluate
from pricer.deep_neural_network import DeepNeuralNetworkRunner
from pricer.items import Item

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


runner = DeepNeuralNetworkRunner(train, val[:1000])
runner.setup()

# If you want to train this yourself


# runner.train(epochs=5)
# runner.save('deep_neural_network.pth')

#runner.load('deep_neural_network.pth')                          # to load on a MAC
runner.load('deep_neural_network.pth', 'cpu')        

def deep_neural_network(item):
    return runner.inference(item)

evaluate(deep_neural_network, test)