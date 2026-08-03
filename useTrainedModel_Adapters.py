from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="cpu",
    torch_dtype="auto"
)

# Step 2: Load your trained adapter

model = PeftModel.from_pretrained(
    base_model,
    "outputs_openorca/adapter"
)

model.eval()

prompt = """### SYSTEM
You are a helpful assistant.

### USER
Explain what machine learning is.

### ASSISTANT
"""

inputs = tokenizer(prompt, return_tensors="pt")

output = model.generate(
    **inputs,
    max_new_tokens=200,
    temperature=0.7
)

print(tokenizer.decode(output[0], skip_special_tokens=True))