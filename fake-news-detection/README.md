# Fake News Detection NLP Project 🚀

A full-stack Natural Language Processing (NLP) application designed to detect whether a news article is real or fake. This project demonstrates core NLP techniques including text normalization, lemmatization, and TF-IDF vectorization to power a Logistic Regression classifier.

## Architecture

The project consists of three main parts:
1. **Machine Learning Pipeline**: A Logistic Regression model trained on TF-IDF vectorized news articles. The training logic is available in `notebooks/fake_news_detection.ipynb`.
2. **Backend (FastAPI)**: A fast, lightweight Python API located in the `backend/` directory that exposes the trained model for predictions. It uses NLTK for text preprocessing before running the text through the model.
3. **Frontend (React)**: A modern, responsive React interface built with Vite, located in the `frontend/` directory.

## Prerequisites

- Python 3.8+
- Node.js 18+

## Setup & Running

### 1. Model Training (Optional)
If you need to regenerate the model weights, open `notebooks/fake_news_detection.ipynb` and run all cells. This will output `fake_news_model.pkl` and `tfidf_vectorizer.pkl` into the `models/` directory.

### 2. Run the Backend API
Navigate to the backend directory and start the FastAPI server:
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```
The API will run at `http://localhost:8000`.

### 3. Run the Frontend App
Navigate to the frontend directory, install dependencies, and start the Vite development server:
```bash
cd frontend
npm install
npm run dev
```
The web app will run at `http://localhost:5173`. Open this URL in your browser to interact with the Fake News Detector.

## Project Structure

- `backend/`: FastAPI application code and requirements.
- `data/`: Directory for dataset CSVs (ignored by git).
- `frontend/`: React frontend application.
- `models/`: Pickled model weights (ignored by git).
- `notebooks/`: Jupyter notebooks used for initial EDA and training.
