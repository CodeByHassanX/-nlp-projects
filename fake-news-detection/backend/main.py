import os
import re
import string
import joblib
import nltk
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Initialize FastAPI
app = FastAPI(title="Fake News Detection API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify the exact frontend origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request Model
class NewsRequest(BaseModel):
    text: str

# Download NLTK data (we do this once on startup if not already present)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Preprocessing Function
def clean_text_with_lemmatization(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    words = [word for word in words if word not in stop_words]
    words = [lemmatizer.lemmatize(word) for word in words]
    return " ".join(words)

# Global variables for model and vectorizer
model = None
tfidf = None

@app.on_event("startup")
def load_artifacts():
    global model, tfidf
    model_path = os.path.join(os.path.dirname(__file__), "..", "models", "fake_news_model.pkl")
    tfidf_path = os.path.join(os.path.dirname(__file__), "..", "models", "tfidf_vectorizer.pkl")
    
    try:
        model = joblib.load(model_path)
        tfidf = joblib.load(tfidf_path)
        print("Model and vectorizer loaded successfully.")
    except Exception as e:
        print(f"Error loading artifacts: {e}")
        # Not exiting immediately to allow API to start, but prediction will fail gracefully

@app.get("/")
def read_root():
    return {"message": "Fake News Detection API is running!"}

@app.post("/api/predict")
def predict_news(request: NewsRequest):
    if not model or not tfidf:
        raise HTTPException(status_code=500, detail="Machine learning models are not loaded.")
    
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    try:
        # Preprocess text
        cleaned_text = clean_text_with_lemmatization(request.text)
        
        # Transform text
        text_tfidf = tfidf.transform([cleaned_text])
        
        # Predict
        prediction = model.predict(text_tfidf)[0]
        probability = model.predict_proba(text_tfidf)[0]
        
        if prediction == 0:
            result = "Fake News"
            confidence = float(probability[0])
        else:
            result = "Real News"
            confidence = float(probability[1])
            
        return {
            "prediction": result,
            "confidence": confidence
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
