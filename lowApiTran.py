from transformers import AutoTokenizer, AutoModelForCausalLM



MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL)
tokenizer.pad_token = tokenizer.eos_token

# Load model on CPU
model = AutoModelForCausalLM.from_pretrained(MODEL)

messages = [
    {
        "role": "user",
        "content": "Explain what Artificial Intelligence is."
    }
]
# Quantization Config - this allows us to load the model into memory and use less memory Need CUDA compatible GPU
# quant_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_use_double_quant=True,
#     bnb_4bit_compute_dtype=torch.bfloat16,
#     bnb_4bit_quant_type="nf4"
# )
# Tokenize
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt"
)
memory = model.get_memory_footprint() / 1e6
print(f"Memory footprint: {memory:,.1f} MB")
# Generate
outputs = model.generate(
    inputs,
    max_new_tokens=1000
)

# Decode only the generated response
response = tokenizer.decode(
    outputs[0][inputs.shape[-1]:],
    skip_special_tokens=True
)

print(response)