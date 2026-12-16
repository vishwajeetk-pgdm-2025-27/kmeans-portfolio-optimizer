import os
import json
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

# -----------------------------
# 1. Configuration & Universe
# -----------------------------
RISK_FREE_RATE = 0.065  # 6.5% Indian 10Y G-Sec proxy
PERIOD = "5y"
OPTIMAL_K = 4

NIFTY_50_TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TITAN.NS", "BAJFINANCE.NS", "ULTRACEMCO.NS", "NESTLEIND.NS", "WIPRO.NS",
    "HCLTECH.NS", "M&M.NS", "NTPC.NS", "POWERGRID.NS", "TATAMOTORS.NS",
    "ONGC.NS", "ADANIENT.NS", "ADANIPORTS.NS", "COALINDIA.NS", "JSWSTEEL.NS",
    "TATASTEEL.NS", "BAJAJFINSV.NS", "TECHM.NS", "HINDALCO.NS", "GRASIM.NS",
    "DRREDDY.NS", "CIPLA.NS", "EICHERMOT.NS", "DIVISLAB.NS", "BRITANNIA.NS",
    "APOLLOHOSP.NS", "BPCL.NS", "HEROMOTOCO.NS", "INDUSINDBK.NS", "SBILIFE.NS",
    "HDFCLIFE.NS", "TATACONSUM.NS", "BAJAJ-AUTO.NS", "SHRIRAMFIN.NS", "TRENT.NS"
]

EMERGING_10_TICKERS = [
    "DIXON.NS", "POLYCAB.NS", "HAL.NS", "BEL.NS", "PERSISTENT.NS",
    "COFORGE.NS", "CUMMINSIND.NS", "CGPOWER.NS", "ASTRAL.NS", "TATAELXSI.NS"
]

ALL_TICKERS = NIFTY_50_TICKERS + EMERGING_10_TICKERS

os.makedirs("charts", exist_ok=True)
os.makedirs("data", exist_ok=True)


# -----------------------------
# 2. Fetch 5-Year Historical Data
# -----------------------------
print("Downloading 5-year historical data from Yahoo Finance...")
raw_data = yf.download(ALL_TICKERS, period=PERIOD, auto_adjust=True, progress=False)
prices = raw_data["Close"].dropna(axis=1, thresh=int(len(raw_data) * 0.85)).ffill().dropna()
returns = prices.pct_change().dropna()

valid_nifty = [t for t in NIFTY_50_TICKERS if t in returns.columns]
valid_emerging = [t for t in EMERGING_10_TICKERS if t in returns.columns]
print(f"Loaded {len(valid_nifty)} Nifty 50 stocks + {len(valid_emerging)} Emerging stocks.")


# -----------------------------
# 3. Basket 1: Equal-Weighted Nifty 50 Baseline
# -----------------------------
nifty_returns = returns[valid_nifty]
eq_weights = np.ones(len(valid_nifty)) / len(valid_nifty)

nifty_port_daily = nifty_returns.dot(eq_weights)
nifty_ann_return = float(nifty_port_daily.mean() * 252)
nifty_ann_vol = float(nifty_port_daily.std() * np.sqrt(252))
nifty_sharpe = float((nifty_ann_return - RISK_FREE_RATE) / nifty_ann_vol)

print("\n--- Basket 1: Equal-Weighted Nifty 50 ---")
print(f"Annualized Return     : {nifty_ann_return * 100:.2f}%")
print(f"Annualized Volatility : {nifty_ann_vol * 100:.2f}%")
print(f"Sharpe Ratio          : {nifty_sharpe:.2f}")


# -----------------------------
# 4. Feature Engineering & K-Means Clustering (Nifty 50 + 10 Emerging)
# -----------------------------
ann_ret = returns.mean() * 252
ann_vol = returns.std() * np.sqrt(252)
stock_sharpe = (ann_ret - RISK_FREE_RATE) / ann_vol

metrics_df = pd.DataFrame({
    "Ticker": returns.columns,
    "Universe": ["Emerging 10" if t in valid_emerging else "Nifty 50" for t in returns.columns],
    "Return": ann_ret.values,
    "Volatility": ann_vol.values,
    "Sharpe": stock_sharpe.values
})

# Standardize features for K-Means
scaler = StandardScaler()
X_scaled = scaler.fit_transform(metrics_df[["Return", "Volatility"]])

# Elbow Method & Silhouette Scores (K = 1 to 10)
inertias = []
sil_scores = {}
for k in range(1, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(float(km.inertia_))
    if k >= 2:
        sil_scores[k] = float(silhouette_score(X_scaled, labels))

# Fit final K-Means model
kmeans = KMeans(n_clusters=OPTIMAL_K, random_state=42, n_init=10)
raw_labels = kmeans.fit_predict(X_scaled)
raw_centroids = scaler.inverse_transform(kmeans.cluster_centers_)

# Sort cluster IDs from lowest to highest volatility (column 1 = Volatility)
vol_order = np.argsort(raw_centroids[:, 1])
cluster_remap = {old_id: new_id for new_id, old_id in enumerate(vol_order)}

CLUSTER_NAMES = {
    0: "Low-Risk Defensive",
    1: "Balanced Core",
    2: "Moderate Growth",
    3: "High-Growth / High-Vol"
}

metrics_df["Cluster"] = [cluster_remap[c] for c in raw_labels]
metrics_df["Cluster_Label"] = metrics_df["Cluster"].map(CLUSTER_NAMES)
centroids = raw_centroids[vol_order]


# -----------------------------
# 5. Basket 2: Cluster-Diversified Portfolio (Minimum-Variance Optimization)
# -----------------------------
# Select top 6 risk-adjusted stocks from each cluster (24 stocks total)
selected_frames = []
for c in range(OPTIMAL_K):
    cluster_subset = metrics_df[metrics_df["Cluster"] == c].sort_values(
        by="Sharpe", ascending=False
    ).head(6)
    selected_frames.append(cluster_subset)

selected_df = pd.concat(selected_frames).copy()
opt_tickers = selected_df["Ticker"].tolist()
n_assets = len(opt_tickers)

# Annualized covariance matrix of the selected cluster stocks
cov_matrix = returns[opt_tickers].cov() * 252

def portfolio_volatility(weights):
    return np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

# Constraints: weights sum to 1, each stock between 1% and 10% (keeps all clusters active)
constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
bounds = tuple((0.01, 0.10) for _ in range(n_assets))
init_weights = np.ones(n_assets) / n_assets

result = minimize(
    portfolio_volatility,
    init_weights,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints
)
opt_weights = result.x
selected_df["Weight"] = opt_weights

opt_tickers = selected_df["Ticker"].tolist()
opt_port_daily = returns[opt_tickers].dot(opt_weights)
opt_ann_return = float(opt_port_daily.mean() * 252)
opt_ann_vol = float(opt_port_daily.std() * np.sqrt(252))
opt_sharpe = float((opt_ann_return - RISK_FREE_RATE) / opt_ann_vol)

vol_reduction_pct = ((nifty_ann_vol - opt_ann_vol) / nifty_ann_vol) * 100
sharpe_improvement_pct = ((opt_sharpe - nifty_sharpe) / nifty_sharpe) * 100

print("\n--- Basket 2: K-Means Cluster-Diversified Portfolio ---")
print(f"Annualized Return     : {opt_ann_return * 100:.2f}%")
print(f"Annualized Volatility : {opt_ann_vol * 100:.2f}% ({vol_reduction_pct:.1f}% reduction)")
print(f"Sharpe Ratio          : {opt_sharpe:.2f} (+{sharpe_improvement_pct:.1f}% improvement)")
print(f"Silhouette Score (K={OPTIMAL_K}): {sil_scores[OPTIMAL_K]:.3f}")


# -----------------------------
# 6. Generate & Save Matplotlib/Seaborn Graphs
# -----------------------------
sns.set_theme(style="whitegrid")

# Graph 1: Elbow Method
plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), inertias, marker="o", linewidth=2.5, color="#1e3a8a")
plt.axvline(x=OPTIMAL_K, color="#ef4444", linestyle="--", label=f"Optimal K = {OPTIMAL_K}")
plt.title("Elbow Method for Optimal K (Nifty 50 + 10 Emerging Stocks)", fontsize=13, fontweight="bold")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Within-Cluster Sum of Squares (Inertia)")
plt.legend()
plt.tight_layout()
plt.savefig("charts/1_elbow_method.png", dpi=150)
plt.show()

# Graph 2: K-Means Cluster Scatter Plot
plt.figure(figsize=(10, 6))
palette = ["#2563eb", "#10b981", "#f59e0b", "#8b5cf6"]
sns.scatterplot(
    data=metrics_df,
    x="Volatility",
    y="Return",
    hue="Cluster_Label",
    style="Universe",
    palette=palette,
    s=95,
    alpha=0.88
)
plt.scatter(
    centroids[:, 1], centroids[:, 0],
    c="#dc2626", marker="X", s=220, label="Cluster Centroids", zorder=5
)
plt.title("K-Means Clustering: Annualized Return vs. Volatility (5-Year Data)", fontsize=13, fontweight="bold")
plt.xlabel("Annualized Volatility")
plt.ylabel("Annualized Return")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig("charts/2_kmeans_clusters.png", dpi=150)
plt.show()

# Graph 3: Portfolio Comparison (Volatility & Sharpe Ratio)
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
labels = ["Nifty 50\n(Equal-Weighted)", "K-Means\n(Cluster-Diversified)"]

axes[0].bar(labels, [nifty_ann_vol * 100, opt_ann_vol * 100], color=["#94a3b8", "#1e3a8a"], width=0.5)
axes[0].set_title("Annualized Volatility (%) — Lower is Better", fontweight="bold")
axes[0].set_ylabel("Volatility (%)")
for idx, val in enumerate([nifty_ann_vol * 100, opt_ann_vol * 100]):
    axes[0].text(idx, val + 0.3, f"{val:.2f}%", ha="center", fontweight="bold")

axes[1].bar(labels, [nifty_sharpe, opt_sharpe], color=["#94a3b8", "#10b981"], width=0.5)
axes[1].set_title("Sharpe Ratio — Higher is Better", fontweight="bold")
axes[1].set_ylabel("Sharpe Ratio")
for idx, val in enumerate([nifty_sharpe, opt_sharpe]):
    axes[1].text(idx, val + 0.03, f"{val:.2f}", ha="center", fontweight="bold")

plt.suptitle("Portfolio Performance Comparison | Developed by Vishwajeet Kolse", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("charts/3_portfolio_comparison.png", dpi=150)
plt.show()


# -----------------------------
# 7. Export Results to JSON for Vercel Frontend
# -----------------------------
export_payload = {
    "meta": {
        "project": "Stock Portfolio Optimization using K-Means Clustering",
        "developer": "Vishwajeet Kolse",
        "period": "5 Years (Daily NSE Data)",
        "risk_free_rate": RISK_FREE_RATE,
        "optimal_k": OPTIMAL_K,
        "silhouette_score": round(sil_scores[OPTIMAL_K], 3),
        "total_stocks": len(metrics_df)
    },
    "baskets": {
        "nifty50_baseline": {
            "name": "Nifty 50 Equal-Weighted",
            "annual_return_pct": round(nifty_ann_return * 100, 2),
            "volatility_pct": round(nifty_ann_vol * 100, 2),
            "sharpe_ratio": round(nifty_sharpe, 2)
        },
        "kmeans_diversified": {
            "name": "K-Means Cluster-Diversified (Nifty 50 + 10 Emerging)",
            "annual_return_pct": round(opt_ann_return * 100, 2),
            "volatility_pct": round(opt_ann_vol * 100, 2),
            "sharpe_ratio": round(opt_sharpe, 2)
        },
        "delta": {
            "volatility_reduction_pct": round(vol_reduction_pct, 2),
            "sharpe_gain": round(opt_sharpe - nifty_sharpe, 2)
        }
    },
    "elbow_curve": [{"k": i + 1, "inertia": round(val, 2)} for i, val in enumerate(inertias)],
    "stocks": [
        {
            "ticker": row["Ticker"].replace(".NS", ""),
            "universe": row["Universe"],
            "return_pct": round(row["Return"] * 100, 2),
            "volatility_pct": round(row["Volatility"] * 100, 2),
            "sharpe": round(row["Sharpe"], 2),
            "cluster": int(row["Cluster"])
        }
        for _, row in metrics_df.iterrows()
    ],
    "selected_portfolio": [
        {
            "ticker": row["Ticker"].replace(".NS", ""),
            "universe": row["Universe"],
            "cluster": int(row["Cluster"]),
            "return_pct": round(row["Return"] * 100, 2),
            "volatility_pct": round(row["Volatility"] * 100, 2),
            "sharpe": round(row["Sharpe"], 2),
            "weight_pct": round(row["Weight"] * 100, 2)
        }
        for _, row in selected_df.sort_values(by="Weight", ascending=False).iterrows()
    ]
}

with open("data/portfolio_data.json", "w") as f:
    json.dump(export_payload, f, indent=2)

print("\nSaved charts to /charts and exported dashboard data to data/portfolio_data.json.")