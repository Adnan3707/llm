import os
import json
import re

from dotenv import load_dotenv
from huggingface_hub import InferenceClient

load_dotenv()

HF_API_KEY = os.getenv("HUGGINGFACE_API_KEY")

MODEL = "Qwen/Qwen2.5-7B-Instruct"

client = InferenceClient(
    api_key=HF_API_KEY,
)


# ======================================================
# Simple Generation
# ======================================================

def simple_text_generation(txt):

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": f"{txt}"
            }
        ],
        temperature=0.7,
        max_tokens=20000,
    )

    return response.choices[0].message.content


# ======================================================
# System Prompt
# ======================================================

def advanced_generation_with_prompts():

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful programming assistant. Answer in simple steps."
            },
            {
                "role": "user",
                "content": "How do I read a  files in Python?"
            }
        ],
        temperature=0.4,
        max_tokens=500,
    )

    return response.choices[0].message.content

def custom_generation_with_prompts(system,user):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": f"{system}"
            },
            {
                "role": "user",
                "content": f"{user}"
            }
        ],
        temperature=0.4,
        max_tokens=700,
    )
    return response.choices[0].message.content


# Streams ==========================
def custom_generation_with_prompts_stream(system, user):
    stream = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": system,
            },
            {
                "role": "user",
                "content": user,
            },
        ],
        temperature=0.4,
        max_tokens=700,
        stream=True,
    )

    full_response = ""

    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            content = chunk.choices[0].delta.content
            print(content, end="", flush=True)  # Prints tokens as they arrive
            full_response += content

    print()  # New line after streaming finishes
    return full_response


# ======================================================
# JSON Output
# ======================================================

def generate_json_response():

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "Return ONLY valid JSON."
            },
            {
                "role": "user",
                "content": """
                Generate a user.

                name: John Doe
                age: 30
                email: john@example.com
                """
            }
        ],
        temperature=0,
        max_tokens=300,
    )

    text = response.choices[0].message.content

    try:
        return json.loads(text)

    except:

        match = re.search(r"\{.*\}", text, re.DOTALL)

        if match:
            return json.loads(match.group())

        return text


# ======================================================
# Wrapper Class
# ======================================================

class HuggingFaceAPI:

    def __init__(self, model=MODEL):

        self.model = model

        self.client = InferenceClient(
            api_key=HF_API_KEY
        )

    def generate(self, prompt):

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return response.choices[0].message.content

    def generate_with_system(self, system, user):

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": system
                },
                {
                    "role": "user",
                    "content": user
                }
            ]
        )

        return response.choices[0].message.content


# ======================================================
# Test
# ======================================================

if __name__ == "__main__":

    print(simple_text_generation())

    print("-" * 60)

    print(advanced_generation_with_prompts())

    print("-" * 60)

    print(generate_json_response())

    print("-" * 60)

    hf = HuggingFaceAPI()

    print(hf.generate("Explain FastAPI"))