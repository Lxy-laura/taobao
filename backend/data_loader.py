import os
import pandas as pd
import numpy as np
from datetime import datetime

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "UserBehavior.csv")
COLUMNS = ["user_id", "item_id", "category_id", "behavior_type", "timestamp"]

def load_data(n_rows=500000):
    print("=" * 60)
    print("Loading Taobao User Behavior Data...")
    print("=" * 60)
    if not os.path.exists(DATA_PATH):
        print("[ERROR] File not found: " + DATA_PATH)
        print("Please place UserBehavior.csv in data/ folder")
        return pd.DataFrame()
    print("[LOAD] Reading " + str(n_rows) + " rows...")
    df = pd.read_csv(DATA_PATH, nrows=n_rows, names=COLUMNS, header=None)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    df["date"] = df["timestamp"].dt.date
    df["date_str"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    df["hour"] = df["timestamp"].dt.hour
    df["weekday"] = df["timestamp"].dt.weekday
    print("  Users: " + str(df["user_id"].nunique()))
    print("  Items: " + str(df["item_id"].nunique()))
    print("  Records: " + str(len(df)))
    print()
    return df

if __name__ == "__main__":
    df = load_data()
    if not df.empty:
        print(df.head())
