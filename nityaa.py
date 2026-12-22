# %% [markdown]
# # Fine-tune a persona model
#
# Run the cells from top to bottom in a Jupyter-compatible environment.

# %%
# Check if GPU is available and print the device name
import torch
print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# %%
import os
from google.colab import drive

drive.mount('/content/drive')

jsonl_path = "/content/drive/MyDrive/AI_Models/custom_personas.jsonl"
os.makedirs(os.path.dirname(jsonl_path), exist_ok=True)

if not os.path.isfile(jsonl_path):
    raise FileNotFoundError(
        f"Upload custom_personas.jsonl to Google Drive at {jsonl_path}, then rerun this cell."
    )
print(f"Using custom_personas.jsonl ({os.path.getsize(jsonl_path)} bytes)")

# %%
!pip install unsloth
!pip install --no-deps xformers trl peft accelerate bitsandbytes

# %%
from unsloth import FastLanguageModel
import torch
from datasets import concatenate_datasets, load_dataset

# %%
max_seq_length = 2048
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit",
    max_seq_length = max_seq_length,
    dtype = None,
    load_in_4bit = True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
)

# %%
custom_ds = load_dataset("json", data_files=jsonl_path, split="train")
custom_formatted = custom_ds.map(
    lambda x: {"text": [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in x["messages"]]},
    batched=True,
    remove_columns=custom_ds.column_names
)
# Then include `custom_formatted` inside concatenate_datasets([...])

# %%
# Combine and shuffle the training data.
train_dataset = concatenate_datasets([custom_formatted]).shuffle(seed=42)
print(f"Total blended training conversations: {len(train_dataset)}")

# %%
from trl import SFTTrainer
from transformers import TrainingArguments

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = train_dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    args = TrainingArguments(
        per_device_train_batch_size = 4,
        gradient_accumulation_steps = 4,
        warmup_steps = 15,
        max_steps = 220, # ~20 mins on free T4
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 10,
        optim = "adamw_8bit",
        output_dir = "outputs",
    ),
)

# %%
trainer.train()

# %% [markdown]
# ## Export the trained model
#
# Save a quantized GGUF model to Drive in Colab or to the local output folder.

# %%
model.save_pretrained_gguf("nityaa", tokenizer, quantization_method = "q4_k_m")

# %%
import os
import shutil
from pathlib import Path

source_path = Path("nityaa_gguf/Llama-3.2-3B-Instruct.Q4_K_M.gguf")
renamed_path = Path("nityaa_gguf/nityaa-Q4_K_M.gguf")
if source_path.is_file():
    gguf_path = source_path
elif renamed_path.is_file():
    gguf_path = renamed_path
else:
    raise FileNotFoundError(f"GGUF model not found at {source_path} or {renamed_path}")

try:
    from google.colab import drive as colab_drive
except ModuleNotFoundError:
    colab_drive = None

if colab_drive is not None:
    drive_root = Path("/content/drive/MyDrive")
    if not drive_root.is_dir():
        raise RuntimeError("Google Drive is not mounted. Run the Drive mount cell before exporting.")

    dest_path = drive_root / "AI_Models" / "nityaa-Q4_K_M.gguf"
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(gguf_path, dest_path)
    print(f"Done! Saved {os.path.getsize(dest_path) / (1024**3):.2f} GB to {dest_path}")
else:
    print(f"GGUF model saved to: {gguf_path.resolve()}")
