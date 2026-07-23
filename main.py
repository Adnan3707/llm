import os
import glob
from dotenv import load_dotenv
from pathlib import Path

from huggingface_hub import InferenceClient

load_dotenv()

HF_API_KEY = os.getenv("HUGGINGFACE_API_KEY")

MODEL = "Qwen/Qwen2.5-7B-Instruct"

client = InferenceClient(
    api_key=HF_API_KEY,
)

# All Employes Data Into Dict
knowledge = {}

filenames = glob.glob("knowledge-base/employees/*")


for filename in filenames:
    name = Path(filename).stem.split(' ')[-1]
    with open(filename, "r", encoding="utf-8") as f:
        knowledge[name.lower()] = f.read()

SYSTEM_PREFIX = """
You represent Insurellm, the Insurance Tech company.
You are an expert in answering questions about Insurellm; its employees and its products.
You are provided with additional context that might be relevant to the user's question.
Give brief, accurate answers. If you don't know the answer, say so.

Relevant context:
"""
def get_relevant_context_simple(message):
    text = ''.join(ch for ch in message if ch.isalpha() or ch.isspace())
    words = text.lower().split()
    relevant_context = []
    for word in words:
        if word in knowledge:
            relevant_context.append(knowledge[word])
    return relevant_context  

# print(get_relevant_context_simple('Who is Tyler Brooks'))
def additional_context(message):
    relevant_context = get_relevant_context_simple(message)
    if not relevant_context:
        result = "There is no additional context relevant to the user's question."
    else:
        result = "The following additional context might be relevant in answering the user's question:\n\n"
        result += "\n\n".join(relevant_context)
    return result

def chat(message):
    system_message = SYSTEM_PREFIX + additional_context(message)
    messages = [{"role": "system", "content": system_message} ,{"role": "user", "content": message}]
    response = client.chat.completions.create(model=MODEL, messages=messages)
    return response.choices[0].message.content
print('Ask Question')
msg=input()
print(chat(msg))