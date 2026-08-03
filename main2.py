import os
import json

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling , BitsAndBytesConfig
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

# MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
# TOKENIZER_NAME = "Qwen/Qwen2.5-7B-Instruct"
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
TOKENIZER_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Load base model
# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_compute_dtype=torch.float16,
#     bnb_4bit_quant_type="nf4",
# )

# model = AutoModelForCausalLM.from_pretrained(
#     MODEL_NAME,
#     quantization_config=bnb_config,
#     device_map="auto",
# )

# tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,   # CPU-friendly
    device_map=None              # Don't use "auto"
)

model.to("cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# Freeze base model weights
for param in model.parameters():
    param.requires_grad = False
    if param.ndim == 1:
        param.data = param.data.to(torch.float32)

model.gradient_checkpointing_enable()
model.enable_input_require_grads()


class CastOutputToFloat(nn.Sequential):
    def forward(self, x):
        return super().forward(x).to(torch.float32)


model.lm_head = CastOutputToFloat(model.lm_head)


def print_trainable_parameters(model):
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )


# LoRA config
config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, config)
print_trainable_parameters(model)


# Load OpenOrca dataset
# Each row contains: id, system_prompt, question, response
openorca_dataset = load_dataset("Open-Orca/OpenOrca", split="train[:5000]")


def build_prompt(system_prompt, question, response):
    system_prompt = (system_prompt or "").strip()
    question = (question or "").strip()
    response = (response or "").strip()

    if not system_prompt:
        prompt = f"### USER\n{question}\n\n### ASSISTANT\n{response}</s>"
    else:
        prompt = f"### SYSTEM\n{system_prompt}\n\n### USER\n{question}\n\n### ASSISTANT\n{response}</s>"
    return prompt


def tokenize_batch(batch):
    prompts = [
        build_prompt(system_prompt, question, response)
        for system_prompt, question, response in zip(batch["system_prompt"], batch["question"], batch["response"])
    ]
    tokenized = tokenizer(prompts, truncation=True, max_length=512)
    return {
        "input_ids": tokenized["input_ids"],
        "attention_mask": tokenized["attention_mask"],
    }


# Tokenize and remove original columns
processed_dataset = openorca_dataset.map(
    tokenize_batch,
    batched=True,
    remove_columns=openorca_dataset.column_names,
)

training_args = TrainingArguments(
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    warmup_steps=100,
    max_steps=100,
    learning_rate=1e-3,
    fp16=True,
    logging_steps=1,
    output_dir="outputs_openorca",
)

trainer = Trainer(
    model=model,
    train_dataset=processed_dataset,
    args=training_args,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
)

model.config.use_cache = False
trainer.train()

# Optional: save the trained adapter
model.save_pretrained("outputs_openorca/adapter")
