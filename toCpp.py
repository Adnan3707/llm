import os
import re
import time
from pathlib import Path
import textwrap
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

load_dotenv()

HF_API_KEY = os.getenv("HUGGINGFACE_API_KEY")

MODEL = "Qwen/Qwen2.5-7B-Instruct"
OUTPUT_FILE = Path(__file__).with_name("main.cpp")

SYSTEM_PROMPT = """You are an expert C++ performance engineer.
Convert the supplied Python program to a standalone C++17 program.
Preserve its printed result format and calculation semantics as closely as possible.
Return only complete, valid C++ source code. Do not use Markdown fences or explanations.
"""


def user_prompt_for(python_code: str) -> str:
    return f"""Convert this Python program to optimized C++17.

```python
{python_code}
```
"""


def run_python(code):
    namespace = {"__builtins__": __builtins__, "__name__": "__main__"}

    code = textwrap.dedent(code).strip()

    started_at = time.perf_counter()
    print(f"Python started: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    exec(code, namespace)

    elapsed = time.perf_counter() - started_at
    print(f"Total Python execution time: {elapsed:.6f} seconds")

def clean_cpp(text: str) -> str:
    """Remove a Markdown fence if a model adds one despite the instruction."""
    match = re.fullmatch(r"\s*```(?:cpp|c\+\+|C\+\+)?\s*\n?(.*?)\n?```\s*", text, re.DOTALL)
    return (match.group(1) if match else text).strip() + "\n"


def write_output(cpp: str) -> None:
    OUTPUT_FILE.write_text(cpp, encoding="utf-8")


def port(python_code: str) -> str:
    token = HF_API_KEY
    if not token:
        raise RuntimeError(
            "HF_TOKEN is not set. Create a Hugging Face access token, then set it in "
            "PowerShell with: $env:HF_TOKEN = 'hf_your_token'"
        )

    client = InferenceClient(api_key=token, provider="auto", timeout=120)
    response = client.chat_completion(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt_for(python_code)},
        ],
        max_tokens=4096,
        temperature=0.1,
    )
    cpp = clean_cpp(response.choices[0].message.content or "")
    if not cpp:
        raise RuntimeError("The model returned an empty response.")

    write_output(cpp)
    return cpp


# Kept as a string because this exact program is both executed and sent to Qwen.
pi = """
import time

def calculate(iterations, param1, param2):
    result = 1.0
    for i in range(1, iterations + 1):
        j = i * param1 - param2
        result -= 1 / j
        j = i * param1 + param2
        result += 1 / j
    return result

start_time = time.time()
result = calculate(200_000_000, 4, 1) * 4
end_time = time.time()

print(f"Result: {result:.12f}")
print(f"Execution Time: {end_time - start_time:.6f} seconds")
"""

def main() -> None:
    print("Running Python pi benchmark...\n")
    run_python(pi)

    print("\nGenerating C++ with Qwen...\n")
    cpp = port(pi)
    print(f"C++ saved to: {OUTPUT_FILE}")
    print("\nGenerated C++ preview:\n")
    print(cpp[:1500])


if __name__ == "__main__":
    main()