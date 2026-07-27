import pandas as pd
import numpy as np


def get_overview_stats(df):
    df_buy = df[df["behavior_type"] == "buy"]
    return {
        "total_users": int(df["user_id"].nunique()),
        "total_items": int(df["item_id"].nunique()),
        "total_records": len(df),
        "total_purchases": len(df_buy),
        "total_buyers": int(df_buy["user_id"].nunique()),
        "date_range": f'{df["date"].min()} ~ {df["date"].max()}',
        "avg_daily_users": round(len(df) / df["date"].nunique(), 0)
    }


def get_behavior_funnel(df):
    counts = df["behavior_type"].value_counts()
    order = ["pv", "fav", "cart", "buy"]
    data = {"behavior": order, "count": [counts.get(b, 0) for b in order]}
    funnel = pd.DataFrame(data)
    total = funnel["count"].iloc[0]
    if total > 0:
        funnel["rate"] = (funnel["count"] / total * 100).round(2)
    return funnel


def get_daily_trend(df):
    return df.groupby("date_str").agg(
        total_actions=("behavior_type", "count"),
        users=("user_id", "nunique")
    ).reset_index().sort_values("date_str")


def get_hourly_pattern(df):
    return df.groupby("hour").agg(
        actions=("behavior_type", "count"),
        users=("user_id", "nunique")
    ).reset_index().sort_values("hour")


def get_category_analysis(df, top_n=20):
    cat = df.groupby("category_id").agg(
        pv_count=("behavior_type", lambda x: (x == "pv").sum()),
        buy_count=("behavior_type", lambda x: (x == "buy").sum())
    ).reset_index()
    cat = cat[cat["pv_count"] > 0].copy()
    cat["buy_rate"] = (cat["buy_count"] / cat["pv_count"] * 100).round(4)
    return cat.sort_values("pv_count", ascending=False).head(top_n)


def get_user_segments(df):
    us = df.groupby("user_id").agg(
        total=("behavior_type", "count"),
        pv=("behavior_type", lambda x: (x == "pv").sum()),
        cart=("behavior_type", lambda x: (x == "cart").sum()),
        buy=("behavior_type", lambda x: (x == "buy").sum())
    ).reset_index()
    us["buy_rate"] = (us["buy"] / us["total"] * 100).round(2)

    def seg(r):
        if r["buy"] == 0: return "浏览用户"
        if r["buy"] <= 2: return "轻度购买"
        if r["buy"] <= 5: return "中度购买"
        return "重度购买"

    us["segment"] = us.apply(seg, axis=1)
    return us


def get_weekday_analysis(df):
    """星期分布分析 - 按周一到周日排序"""
    # 定义正确的星期名称映射 (0=周一, 6=周日)
    weekday_name_map = {
        0: "周一",
        1: "周二",
        2: "周三",
        3: "周四",
        4: "周五",
        5: "周六",
        6: "周日"
    }

    # 统计每天的行为数
    wd = df.groupby("weekday").agg(
        actions=("behavior_type", "count"),
        users=("user_id", "nunique"),
        buys=("behavior_type", lambda x: (x == "buy").sum())
    ).reset_index()

    # 添加中文名称
    wd["weekday_name"] = wd["weekday"].map(weekday_name_map)

    # 按周一到周日排序（0到6）
    wd = wd.sort_values("weekday").reset_index(drop=True)

    return wd


def get_all_analysis(df):
    return {
        "overview": get_overview_stats(df),
        "funnel": get_behavior_funnel(df),
        "daily_trend": get_daily_trend(df),
        "hourly": get_hourly_pattern(df),
        "categories": get_category_analysis(df),
        "user_segments": get_user_segments(df),
        "weekday": get_weekday_analysis(df)
    }


# ========== 增强分析: K-Means聚类 + Apriori关联规则 + 收入贡献 ==========

def get_user_features_for_clustering(df):
    """提取用户特征用于K-Means聚类"""
    us = get_user_segments(df)
    features = us[["user_id", "total", "pv", "cart", "buy", "buy_rate"]].copy()
    features["pv_ratio"] = features["pv"] / features["total"]
    features["cart_ratio"] = features["cart"] / features["total"]
    features["buy_ratio"] = features["buy"] / features["total"]
    return features.fillna(0)


def get_kmeans_clustering(df, n_clusters=4):
    """K-Means 用户聚类"""
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans

    features = get_user_features_for_clustering(df)
    cluster_cols = ["total", "pv", "cart", "buy", "buy_rate", "pv_ratio", "cart_ratio", "buy_ratio"]

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features[cluster_cols])

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    features["cluster"] = km.fit_predict(scaled)

    cluster_stats = features.groupby("cluster")[cluster_cols].mean().round(2)
    cluster_sizes = features["cluster"].value_counts().sort_index()
    cluster_stats["count"] = cluster_sizes
    cluster_stats["pct"] = (cluster_sizes / len(features) * 100).round(1)

    return {
        "user_clusters": features[["user_id", "cluster"]],
        "cluster_stats": cluster_stats.reset_index(),
        "labels": km.fit_predict(scaled).tolist()
    }


def get_apriori_rules(df, min_support=0.005, min_threshold=1.0):
    """Apriori 关联规则挖掘"""
    try:
        from mlxtend.frequent_patterns import apriori, association_rules

        purchases = df[df["behavior_type"] == "buy"].copy()
        if len(purchases) == 0:
            return {"rules": [], "itemsets": []}

        # Create basket: each basket = items bought by a user on a date
        purchases["basket_id"] = purchases["user_id"].astype(str) + "_" + purchases["date_str"]

        # Group items in each basket
        basket = purchases.groupby(["basket_id", "item_id"]).size().unstack(fill_value=0)
        basket = basket.applymap(lambda x: 1 if x > 0 else 0)

        # Filter out very large baskets to save memory
        if basket.shape[1] > 100:
            # Keep only top 100 items by frequency
            item_counts = basket.sum().sort_values(ascending=False).head(100)
            basket = basket[item_counts.index]

        if basket.shape[0] < 10:
            return {"rules": [], "itemsets": []}

        # Run Apriori
        frequent = apriori(basket, min_support=min_support, use_colnames=True)
        if len(frequent) == 0:
            return {"rules": [], "itemsets": []}

        rules = association_rules(frequent, metric="lift", min_threshold=min_threshold)
        rules = rules.sort_values("lift", ascending=False).head(50)

        result = []
        for _, r in rules.iterrows():
            result.append({
                "antecedents": str(list(r["antecedents"])),
                "consequents": str(list(r["consequents"])),
                "support": round(r["support"], 4),
                "confidence": round(r["confidence"], 4),
                "lift": round(r["lift"], 4)
            })

        itemset_list = [{"items": str(list(s["itemsets"])), "support": round(s["support"], 4)} for _, s in
                        frequent.head(20).iterrows()]
        return {"rules": result, "itemsets": itemset_list}
    except Exception as e:
        return {"rules": [], "itemsets": [], "error": str(e)}


def get_revenue_contribution(df):
    """各用户分层的购买贡献度"""
    purchases = df[df["behavior_type"] == "buy"].copy()
    if len(purchases) == 0:
        return []

    # Assign value: each purchase = 1 transaction (no price in this dataset)
    user_stats = get_user_segments(df)
    total_buys = user_stats["buy"].sum()

    result = []
    for seg_name in ["浏览用户", "轻度购买", "中度购买", "重度购买"]:
        subset = user_stats[user_stats["segment"] == seg_name]
        if len(subset) == 0:
            continue
        buys = subset["buy"].sum()
        pct = round(buys / total_buys * 100, 1) if total_buys > 0 else 0
        result.append({
            "segment": seg_name,
            "users": len(subset),
            "total_purchases": int(buys),
            "contribution_pct": pct
        })
    return sorted(result, key=lambda x: x["contribution_pct"], reverse=True)


def get_all_enhanced_analysis(df):
    """获取所有增强分析结果"""
    return {
        "revenue_contribution": get_revenue_contribution(df),
        "kmeans": get_kmeans_clustering(df),
        "apriori": get_apriori_rules(df)
    }