import os
import pandas as pd
from datasets import Dataset, load_from_disk
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    DataCollatorWithPadding, TrainingArguments, Trainer
)
import evaluate
import torch

# -------------------------------
# 0. Device Check
# -------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Training on: {device}")

# -------------------------------
# 1. Load WELFake dataset
# -------------------------------
DATA_PATH = os.path.join("..", "data", "fake_news_dataset", "WELFake_Dataset.csv")

df = pd.read_csv(DATA_PATH)

# Make a single text column
df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")
df["content"] = df["title"] + " " + df["text"]

df = df[["content", "label"]]  # keep only what we need

# Convert to Hugging Face dataset
dataset = Dataset.from_pandas(df)
dataset = dataset.shuffle(seed=42).train_test_split(test_size=0.2)

# -------------------------------
# 2. Tokenizer + Preprocess
# -------------------------------
MODEL_NAME = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tokenizer(
        batch["content"],
        truncation=True,
        padding="max_length",
        max_length=256  # Faster & lighter than 512
    )

TOKENIZED_PATH = "tokenized_welfake"

if os.path.exists(TOKENIZED_PATH):
    print("📂 Loading pre-tokenized dataset...")
    dataset = load_from_disk(TOKENIZED_PATH)
else:
    print("⚡ Tokenizing dataset (first time, may take a while)...")
    dataset = dataset.map(
        tokenize,
        batched=True,
        remove_columns=["content"],
        num_proc=1  # Avoid Windows multiprocessing issues
    )
    dataset.save_to_disk(TOKENIZED_PATH)
    print(f"✅ Tokenized dataset saved to {TOKENIZED_PATH}")

# -------------------------------
# 3. Model + Collator
# -------------------------------
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# -------------------------------
# 4. Metrics
# -------------------------------
accuracy = evaluate.load("accuracy")
f1 = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    return {
        "accuracy": accuracy.compute(predictions=preds, references=labels)["accuracy"],
        "f1": f1.compute(predictions=preds, references=labels, average="weighted")["f1"],
    }

# -------------------------------
# 5. Training
# -------------------------------
training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,   # Lower for 6GB GPU
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_dir="./logs",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    report_to="none",  # Disable TensorBoard to avoid issues
    fp16=True,         # Mixed precision for faster training on GPU
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()

# -------------------------------
# 6. Save Model for FastAPI
# -------------------------------
SAVE_DIR = os.path.join("backend", "app", "model")
os.makedirs(SAVE_DIR, exist_ok=True)

trainer.save_model(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)

print(f"✅ Model trained and saved to {SAVE_DIR}")
