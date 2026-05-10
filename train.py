from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# ── Step 1: Load the base model ─────────────────────────────────────────────
# We're loading qwen2.5-coder:14b in 4bit mode (QLoRA) so it fits in 16GB VRAM.
# max_seq_length controls how many tokens the model can see at once during
# training — 2048 is plenty for short instruction/response pairs like ours.
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/qwen2.5-coder-14b-instruct",
    max_seq_length=2048,
    load_in_4bit=True,       # this is the QLoRA part — quantizes the frozen base model
    dtype=None,              # let Unsloth automatically pick the best dtype for your GPU
)

# ── Step 2: Attach the LoRA adapter ─────────────────────────────────────────
# This is the small trainable layer we talked about. The base model stays frozen
# and only these adapter weights get updated during training.
# r=16 is the "rank" of the adapter — higher means more capacity to learn but
# uses more VRAM. 16 is a solid middle ground for your setup.
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,           # controls how much the adapter influences the output
    lora_dropout=0.05,       # randomly drops connections during training to prevent overfitting
    target_modules=[         # which parts of the model the adapter attaches to
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    bias="none",
    use_gradient_checkpointing=True,  # trades speed for VRAM — keeps training stable
)

# ── Step 3: Format your dataset ──────────────────────────────────────────────
# The model doesn't read raw JSONL — it needs examples wrapped in a consistent
# template so it knows which part is the instruction and which is the response.
# This is the format qwen2.5 was originally trained with, so it understands it.
def format_example(example):
    return {
        "text": f"""<|im_start|>user
{example['instruction']}<|im_end|>
<|im_start|>assistant
{example['response']}<|im_end|>"""
    }

# Load both your train and eval files from the data folder
dataset = load_dataset("json", data_files={
    "train": "./data/train.jsonl",
    "test":  "./data/eval.jsonl"
})

# Apply the formatting template to every example in both splits
dataset = dataset.map(format_example)

# ── Step 4: Configure training ───────────────────────────────────────────────
# These settings control how the training actually runs.
# num_train_epochs=3 means the model will see your full dataset 3 times.
# Think of each pass as another chance for the style to sink in deeper.
training_args = TrainingArguments(
    output_dir="./plato-checkpoints",  # saves progress here in case training stops
    num_train_epochs=3,                # 3 passes through the full dataset
    per_device_train_batch_size=2,     # how many examples to process at once
    gradient_accumulation_steps=4,     # simulates a larger batch without more VRAM
    warmup_steps=10,                   # gradually increases learning rate at the start
    learning_rate=2e-4,                # how aggressively the adapter updates each step
    bf16=True,                         # uses 16bit math — faster and less VRAM
    logging_steps=10,                  # prints training progress every 10 steps
    eval_strategy="epoch",       # checks eval.jsonl performance after each epoch
    save_strategy="epoch",             # saves a checkpoint after each epoch
    load_best_model_at_end=True,       # keeps the best performing checkpoint
)

# ── Step 5: Set up the trainer ───────────────────────────────────────────────
# SFTTrainer stands for Supervised Fine-Tuning Trainer — it's designed specifically
# for training models on instruction/response pairs like ours.
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    dataset_text_field="text",         # tells the trainer which field has our formatted text
    max_seq_length=2048,
    args=training_args,
)

# ── Step 6: Train ────────────────────────────────────────────────────────────
# This is where the magic happens. You'll see a progress bar and loss numbers
# printing out. Loss should generally trend downward — that means PLATO is learning.
print("Starting PLATO training...")
trainer.train()
print("Training complete!")

# ── Step 7: Export to GGUF for Ollama ───────────────────────────────────────
# Once training is done we merge the adapter back into the base model and export
# it as a GGUF file — the format Ollama knows how to load.
# q4_k_m is a quantization method that keeps quality high while keeping file size down.
print("Exporting PLATO to GGUF...")
model.save_pretrained_gguf(
    "plato",                           # output folder name
    tokenizer,
    quantization_method="q4_k_m"      # good balance of quality vs file size
)
print("PLATO exported and ready for Ollama!")