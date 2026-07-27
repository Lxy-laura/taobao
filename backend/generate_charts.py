import os
import sys
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")  # 必须在import pyplot之前设置

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager


# ========== 中文字体设置（Windows系统） ==========
def setup_chinese_font():
    """设置matplotlib中文字体，解决中文显示问号/方块问题"""

    # 方法1：尝试常见的中文字体名称
    font_names = [
        'Microsoft YaHei',  # 微软雅黑（Win10/11自带）
        'SimHei',  # 黑体
        'SimSun',  # 宋体
        'KaiTi',  # 楷体
        'FangSong',  # 仿宋
        'Microsoft JhengHei',  # 微软正黑体
        'Yu Gothic UI',  # Win10日文字体（也支持中文）
    ]

    # 获取系统所有可用字体
    available_fonts = {f.name for f in font_manager.fontManager.ttflist}

    # 逐个尝试，找到第一个可用的中文字体
    for font_name in font_names:
        if font_name in available_fonts:
            plt.rcParams['font.sans-serif'] = [font_name] + plt.rcParams['font.sans-serif']
            plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
            print(f"[字体设置] 使用字体: {font_name}")
            return True

    # 方法2：如果方法1失败，尝试从Windows字体目录直接加载
    font_file_paths = [
        r'C:\Windows\Fonts\msyh.ttc',  # 微软雅黑
        r'C:\Windows\Fonts\msyhbd.ttc',  # 微软雅黑粗体
        r'C:\Windows\Fonts\msyhl.ttc',  # 微软雅黑细体
        r'C:\Windows\Fonts\simhei.ttf',  # 黑体
        r'C:\Windows\Fonts\simsun.ttc',  # 宋体
        r'C:\Windows\Fonts\simkai.ttf',  # 楷体
        r'C:\Windows\Fonts\simfang.ttf',  # 仿宋
    ]

    for font_path in font_file_paths:
        if os.path.exists(font_path):
            try:
                font_manager.fontManager.addfont(font_path)
                font_prop = font_manager.FontProperties(fname=font_path)
                font_name = font_prop.get_name()
                plt.rcParams['font.sans-serif'] = [font_name] + plt.rcParams['font.sans-serif']
                plt.rcParams['axes.unicode_minus'] = False
                print(f"[字体设置] 从文件加载: {font_name}")
                return True
            except:
                continue

    # 如果都失败了，给出警告
    print("[字体设置] 警告: 未找到中文字体，中文可能显示为问号或方块")
    return False


# 调用字体设置函数（必须在绘图之前调用）
setup_chinese_font()
# ==================================================

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from data_loader import load_data
from analysis import *

REPORT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

print("[CHARTS] Loading data...")
df = load_data(n_rows=500000)
if df.empty:
    print("No data loaded. Exiting.")
    sys.exit(1)

charts = []

# ========== Chart 1: 行为漏斗图 ==========
print("[CHARTS] 1. 行为漏斗图...")
funnel = get_behavior_funnel(df)
colors = ["#3498db", "#2ecc71", "#f39c12", "#e74c3c"]
fig, ax = plt.subplots(figsize=(8, 6))
bars = ax.barh(range(4), funnel["count"][::-1], color=colors[::-1])
labels = ["浏览(pv)", "收藏(fav)", "加购(cart)", "购买(buy)"]
ax.set_yticks(range(4))
ax.set_yticklabels(labels[::-1])
ax.set_xlabel("行为数量")
ax.set_title("用户行为漏斗分析", fontsize=14, fontweight="bold")
for i, (v, r) in enumerate(zip(funnel["count"].values[::-1], funnel["rate"].values[::-1])):
    ax.text(v + 1000, i, f"{v:,} ({r}%)", va="center", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "01_behavior_funnel.png"), dpi=150)
plt.close()

# ========== Chart 2: 每日行为趋势 ==========
print("[CHARTS] 2. 每日行为趋势...")
daily = get_daily_trend(df)
fig, ax1 = plt.subplots(figsize=(14, 5))
ax1.plot(daily["date_str"], daily["total_actions"], color="#3498db", linewidth=2, marker="o", markersize=3)
ax1.set_xlabel("日期")
ax1.set_ylabel("行为总数", color="#3498db")
ax1.tick_params(axis="y", labelcolor="#3498db")
ax2 = ax1.twinx()
ax2.plot(daily["date_str"], daily["users"], color="#e74c3c", linewidth=2, marker="s", markersize=3)
ax2.set_ylabel("活跃用户数", color="#e74c3c")
ax2.tick_params(axis="y", labelcolor="#e74c3c")
plt.title("每日用户行为与活跃用户趋势", fontsize=14, fontweight="bold")
plt.xticks(range(0, len(daily), 5))
fig.autofmt_xdate()
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "02_daily_trend.png"), dpi=150)
plt.close()

# ========== Chart 3: 每小时行为模式 ==========
print("[CHARTS] 3. 每小时行为模式...")
hourly = get_hourly_pattern(df)
fig, ax = plt.subplots(figsize=(12, 5))
bars = ax.bar(hourly["hour"], hourly["actions"], color="#2ecc71", width=0.8)
for b in bars:
    if int(b.get_x()) in range(9, 22):
        b.set_color("#e74c3c")
ax.set_xlabel("小时")
ax.set_ylabel("行为数量")
ax.set_title("每小时用户行为分布", fontsize=14, fontweight="bold")
ax.set_xticks(range(0, 24))
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "03_hourly_pattern.png"), dpi=150)
plt.close()

# ========== Chart 4: 用户分层饼图 ==========
print("[CHARTS] 4. 用户分层...")
seg = get_user_segments(df)
seg_counts = seg["segment"].value_counts()
colors_pie = ["#e74c3c", "#f39c12", "#2ecc71", "#3498db"]
fig, ax = plt.subplots(figsize=(8, 8))
wedges, texts, autotexts = ax.pie(
    seg_counts.values, labels=seg_counts.index, autopct="%1.1f%%",
    colors=colors_pie, startangle=90, textprops={"fontsize": 12}
)
ax.set_title("用户分层分布", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "04_user_segments.png"), dpi=150)
plt.close()

# ========== Chart 5: 收入贡献度 ==========
print("[CHARTS] 5. 收入贡献度...")
revenue = get_revenue_contribution(df)
if revenue:
    fig, ax = plt.subplots(figsize=(8, 6))
    segs = [r["segment"] for r in revenue]
    vals = [r["contribution_pct"] for r in revenue]
    bars = ax.barh(range(len(segs)), vals, color=colors_pie[::-1])
    ax.set_yticks(range(len(segs)))
    ax.set_yticklabels(segs)
    ax.set_xlabel("购买贡献占比(%)")
    ax.set_title("各用户分层购买贡献度", fontsize=14, fontweight="bold")
    for i, v in enumerate(vals):
        ax.text(v + 0.5, i, f"{v}%", va="center", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "05_revenue_contribution.png"), dpi=150)
    plt.close()

# ========== Chart 6: K-Means 聚类 ==========
print("[CHARTS] 6. K-Means 聚类...")
kmeans = get_kmeans_clustering(df)
if "cluster_stats" in kmeans:
    stats = kmeans["cluster_stats"]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(stats))
    ax.bar(x, stats["count"], color=colors_pie)
    ax.set_xticks(x)
    ax.set_xticklabels([f"簇{i}" for i in stats["cluster"]])
    ax.set_ylabel("用户数量")
    ax.set_xlabel("聚类簇")
    ax.set_title("K-Means 用户聚类结果", fontsize=14, fontweight="bold")
    for i, (c, p) in enumerate(zip(stats["count"], stats["pct"])):
        ax.text(i, c + 10, f"{c} ({p}%)", ha="center")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "06_kmeans_clusters.png"), dpi=150)
    plt.close()

# ========== Chart 7: 关联规则 ==========
print("[CHARTS] 7. 关联规则...")
apriori = get_apriori_rules(df, min_support=0.003, min_threshold=1.0)
if apriori["rules"]:
    rules_df = pd.DataFrame(apriori["rules"])
    fig, ax = plt.subplots(figsize=(10, max(4, len(rules_df) * 0.3)))
    rules_df = rules_df.head(15)
    colors_rule = plt.cm.RdYlGn(rules_df["lift"] / rules_df["lift"].max())
    ax.barh(range(len(rules_df)), rules_df["lift"], color=colors_rule)
    ax.set_yticks(range(len(rules_df)))
    ax.set_yticklabels([f"{r[:20]}..." for r in rules_df["antecedents"]])
    ax.set_xlabel("提升度(Lift)")
    ax.set_title("商品关联规则 Top 15", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "07_association_rules.png"), dpi=150)
    plt.close()

# ========== Chart 8: 星期分布（新增！） ==========
print("[CHARTS] 8. 星期分布...")
weekday = get_weekday_analysis(df)
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(range(len(weekday)), weekday["actions"], color="#3498db", width=0.6)
# 周末用橙色标出
for i, wd in enumerate(weekday["weekday"]):
    if wd >= 5:  # 周六(5)和周日(6)
        bars[i].set_color("#e74c3c")
ax.set_xticks(range(len(weekday)))
ax.set_xticklabels(weekday["weekday_name"])
ax.set_xlabel("星期")
ax.set_ylabel("行为数量")
ax.set_title("每周各天用户行为分布", fontsize=14, fontweight="bold")
for i, v in enumerate(weekday["actions"]):
    ax.text(i, v + 500, f"{v:,}", ha="center", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "08_weekday_pattern.png"), dpi=150)
plt.close()

# ========== 完成 ==========
print(f"\n[CHARTS] 生成完成！共生成 {len([f for f in os.listdir(REPORT_DIR) if f.endswith('.png')])} 张图表:")
for f in sorted(os.listdir(REPORT_DIR)):
    if f.endswith('.png'):
        print(f"  - {f}")
print(f"\n图表保存在: {REPORT_DIR}")