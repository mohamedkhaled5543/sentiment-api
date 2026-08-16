import re
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


def clean_text(text: str) -> str:
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = text.lower()
    return text


class ReviewInput(BaseModel):
    review: str


@app.post("/predict-sentiment")
def predict_sentiment(data: ReviewInput):
    cleaned = clean_text(data.review)
    vect = vectorizer.transform([cleaned])
    pred = model.predict(vect)[0]
    proba = model.predict_proba(vect)[0]
    confidence = float(max(proba))
    sentiment = "positive" if pred == 1 else "negative"
    return {
        "sentiment": sentiment,
        "confidence": round(confidence, 4)
    }


@app.get("/")
def health():
    return {"status": "ok"}
