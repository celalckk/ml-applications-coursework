from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
from contextlib import asynccontextmanager
import os
from transformers import pipeline

data_store = {}
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading models and data...")
    
    try:
        ml_models["sentiment"] = pipeline(
            "sentiment-analysis", 
            model="distilbert-base-uncased-finetuned-sst-2-english"
        )
        print("Sentiment model loaded.")
    except Exception as e:
        print(f"Error loading sentiment model: {e}")

    # 2. RecSys Verilerini Yükle
    base_path = "task2_recsys/data/ml-latest-small"
    movies_path = os.path.join(base_path, "movies.csv")
    ratings_path = os.path.join(base_path, "ratings.csv")
    
    if os.path.exists(movies_path) and os.path.exists(ratings_path):
        data_store["movies"] = pd.read_csv(movies_path)
        data_store["ratings"] = pd.read_csv(ratings_path)
        data_store["df"] = data_store["ratings"].merge(data_store["movies"], on="movieId")
        print("RecSys data loaded.")
        
    yield
    
    data_store.clear()
    ml_models.clear()

app = FastAPI(title="Combined ML API", lifespan=lifespan)

class SentimentRequest(BaseModel):
    text: str

class ContentBasedRequest(BaseModel):
    title: str
    top_n: int = 5

class HeuristicRequest(BaseModel):
    strategy: str
    top_n: int = 5

# --- Endpoints

@app.get("/health")
def health_check():
    return {"status": "ok", "sentiment_ready": "sentiment" in ml_models, "data_loaded": "movies" in data_store}


@app.post("/predict/sentiment")
def predict_sentiment(req: SentimentRequest):
    if "sentiment" not in ml_models:
        raise HTTPException(status_code=500, detail="Model not loaded.")
    result = ml_models["sentiment"](req.text)[0]
    return {"text": req.text, "label": result["label"], "score": round(result["score"], 4)}

@app.post("/recommend/content-based")
def content_based(req: ContentBasedRequest):
    if "movies" not in data_store:
        raise HTTPException(status_code=500, detail="Data not loaded.")
    movies = data_store["movies"]
    matches = movies[movies["title"].str.contains(req.title, case=False, na=False, regex=False)]
    if matches.empty:
        raise HTTPException(status_code=404, detail=f"Movie '{req.title}' not found.")
    
    target_genres = matches.iloc[0]["genres"].split("|")
    recs = movies[movies["genres"].str.contains(target_genres[0], na=False)].head(req.top_n)
    return {"source_movie": matches.iloc[0]["title"], "recommendations": recs[["title", "genres"]].to_dict(orient="records")}

@app.post("/recommend/heuristic")
def heuristic(req: HeuristicRequest):
    if "df" not in data_store:
        raise HTTPException(status_code=500, detail="Data not loaded.")
    df = data_store["df"]
    if req.strategy == "popular":
        stats = df.groupby(["movieId", "title"]).agg(avg_rating=("rating", "mean"), num_ratings=("rating", "count")).reset_index()
        stats = stats[stats["num_ratings"] >= 50]
        stats["score"] = stats["avg_rating"] * (stats["num_ratings"] ** 0.5)
        top = stats.sort_values("score", ascending=False).head(req.top_n)
        return {"strategy": "popular", "results": top.to_dict(orient="records")}
    return {"message": "Invalid strategy."}