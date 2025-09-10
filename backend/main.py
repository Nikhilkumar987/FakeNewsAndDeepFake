from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware   # ✅ FIX
from app.services.inference_service import predict_fake_news

app = FastAPI()

# ✅ Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # or ["http://localhost:5173"] for more security
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request body format
class NewsItem(BaseModel):
    content: str

@app.get("/")
def home():
    return {"message": "Fake News Detector API is running 🚀"}

@app.post("/predict")
def predict(item: NewsItem):
    result = predict_fake_news(item.content)
    return {"prediction": result}
