from transformers import pipeline
import torch

device = 0 if torch.cuda.is_available() else -1

pipe = pipeline(
    "text-classification",
    model="backend/app/model",
    tokenizer="backend/app/model",
    device=device
)

label_map = {
    "LABEL_0": "REAL",
    "LABEL_1": "FAKE"
}

def predict_fake_news(text: str):
    result = pipe(text)[0]
    return {
        "label": label_map.get(result["label"], result["label"]),
        "score": float(result["score"])
    }
