import os, json, numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader import load_data
from analysis import get_all_analysis, get_all_enhanced_analysis

FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")

from fastapi.responses import JSONResponse

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, (np.bool_,)): return bool(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, pd.Timestamp): return str(obj)
        return super().default(obj)

class ChineseJSONResponse(JSONResponse):
    media_type = "application/json; charset=utf-8"
    def render(self, content):
        return json.dumps(content, cls=NumpyEncoder, ensure_ascii=False).encode("utf-8")

app = FastAPI(title="Taobao User Behavior Analysis API", default_response_class=ChineseJSONResponse)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

df = None
cache = None

def df_to_json(df):
    if df is None or df.empty: return []
    try:
        result = df.to_dict(orient="records")
        return json.loads(json.dumps(result, cls=NumpyEncoder, ensure_ascii=False))
    except:
        return []

@app.on_event("startup")
def startup():
    global df, cache
    print("[STARTUP] Loading Taobao data...")
    df = load_data()
    if not df.empty:
        cache = get_all_analysis(df)
        try:
            enhanced = get_all_enhanced_analysis(df)
            cache["enhanced"] = enhanced
            print("[STARTUP] Enhanced analysis complete")
        except Exception as e:
            print("[STARTUP] Enhanced analysis skipped: " + str(e))
            cache["enhanced"] = {}
        print("[STARTUP] Analysis complete: " + str(len(df)) + " rows")

@app.get("/", response_class=HTMLResponse)
def index():
    path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f: return f.read()
    return "<h1>Frontend not found</h1>"

@app.get("/api/overview")
def overview():
    if not cache: raise HTTPException(503, "No data")
    return cache["overview"]

@app.get("/api/funnel")
def funnel():
    if not cache: raise HTTPException(503, "No data")
    return df_to_json(cache["funnel"])

@app.get("/api/daily-trend")
def daily_trend():
    if not cache: raise HTTPException(503, "No data")
    return df_to_json(cache["daily_trend"])

@app.get("/api/hourly")
def hourly():
    if not cache: raise HTTPException(503, "No data")
    return df_to_json(cache["hourly"])

@app.get("/api/categories")
def categories():
    if not cache: raise HTTPException(503, "No data")
    return df_to_json(cache["categories"])

@app.get("/api/user-segments")
def user_segments():
    if not cache: raise HTTPException(503, "No data")
    return df_to_json(cache["user_segments"])

@app.get("/api/weekday")
def weekday():
    if not cache: raise HTTPException(503, "No data")
    return df_to_json(cache["weekday"])

@app.get("/api/kmeans")
def kmeans():
    if not cache: raise HTTPException(503, "No data")
    enhanced = cache.get("enhanced", {})
    kmeans_data = enhanced.get("kmeans", {})
    stats = kmeans_data.get("cluster_stats", [])
    if hasattr(stats, "to_dict"):
        return stats.to_dict(orient="records")
    return stats

@app.get("/api/apriori")
def apriori():
    if not cache: raise HTTPException(503, "No data")
    enhanced = cache.get("enhanced", {})
    return enhanced.get("apriori", {"rules":[]})

@app.get("/api/revenue")
def revenue():
    if not cache: raise HTTPException(503, "No data")
    enhanced = cache.get("enhanced", {})
    return enhanced.get("revenue_contribution", [])

@app.get("/api/status")
def status():
    loaded = df is not None and not df.empty
    return {"data_loaded": loaded, "rows": len(df) if loaded else 0}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8003)