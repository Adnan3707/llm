import os
from dotenv import load_dotenv
import json

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling , BitsAndBytesConfig
from datasets import load_dataset
from peft import LoraConfig, get_peft_model,prepare_model_for_kbit_training
import wandb
load_dotenv()

# MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
# TOKENIZER_NAME = "Qwen/Qwen2.5-7B-Instruct"
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
TOKENIZER_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
wandb.login(key=os.getenv("WANDB_API_KEY"))

wandb.init(
    project="qwen-openorca-finetuning",
    name="qwen-0.5b-lora-run1",
    config={
        "model": MODEL_NAME,
        "dataset": "Open-Orca/OpenOrca",
        "learning_rate": 1e-3,
        "batch_size": 4,
        "lora_r": 8,
        "lora_alpha": 16,
        "max_steps": 100,
    }
)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
    print(torch.cuda.get_device_properties(0).total_memory / 1024**3)
    # Load base model with 4-bit quantization on GPU
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
else:
    print("CUDA is not available. Falling back to CPU training.")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        device_map=None,
    )
    model.to(device)

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
# model = AutoModelForCausalLM.from_pretrained(
#     MODEL_NAME,
#     torch_dtype=torch.float32,   # CPU-friendly
#     device_map=None              # Don't use "auto"
# )

# model.to("cpu")

# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# Freeze base model weights
for param in model.parameters():
    param.requires_grad = False
    if param.ndim == 1:
        param.data = param.data.to(torch.float32)




class CastOutputToFloat(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, x):
        param = next(self.module.parameters(), None)
        target_dtype = param.dtype if param is not None else x.dtype
        if x.dtype != target_dtype:
            x = x.to(target_dtype)
        return self.module(x).to(torch.float32)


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
    fp16=torch.cuda.is_available(),
    logging_steps=1,
    output_dir="outputs_openorca",
    report_to="wandb",
     run_name="qwen-0.5b-lora-run1",
)

trainer = Trainer(
    model=model,
    train_dataset=processed_dataset,
    args=training_args,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
)

model.config.use_cache = False
trainer.train()
wandb.finish()
# Optional: save the trained adapter
# model.save_pretrained("outputs_openorca/adapter")
