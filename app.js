// -----------------------------
// Tab Navigation
// -----------------------------
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

// -----------------------------
// Code & Git Branches Data
// -----------------------------
const GIT_BRANCHES = [
  {
    name: "main",
    status: "Production (Deployed on Vercel)",
    commit: "a4f91c2 — Release v1.0 dashboard & K-Means pipeline",
    file: "Folder & Deployment Flow",
    code: `# Production Pipeline — Developed by Vishwajeet Kolse
# 1. Run Python engine locally in VS Code:
python model/kmeans_optimizer.py

# 2. Outputs generated automatically:
#    - charts/1_elbow_method.png
#    - charts/2_kmeans_clusters.png
#    - charts/3_portfolio_comparison.png
#    - data/portfolio_data.json

# 3. Deploy static dashboard to Vercel:
vercel --prod`
  },
  {
    name: "feat/data-pipeline",
    status: "Merged into main",
    commit: "8c21d04 — Fetch 5-yr NSE prices for Nifty 50 + 10 Emerging stocks",
    file: "model/kmeans_optimizer.py (Data Ingestion)",
    code: `raw_data = yf.download(ALL_TICKERS, period="5y", auto_adjust=True)
prices = raw_data["Close"].dropna(axis=1, thresh=int(len(raw_data) * 0.85)).ffill().dropna()
returns = prices.pct_change().dropna()

# Basket 1: Equal-Weighted Nifty 50 Baseline
eq_weights = np.ones(len(valid_nifty)) / len(valid_nifty)
nifty_port_daily = returns[valid_nifty].dot(eq_weights)
nifty_ann_vol = nifty_port_daily.std() * np.sqrt(252)
nifty_sharpe = (nifty_port_daily.mean() * 252 - 0.065) / nifty_ann_vol`
  },
  {
    name: "feat/kmeans-clustering",
    status: "Merged into main",
    commit: "5e7b91a — StandardScaler + K-Means (K=4) & Elbow validation",
    file: "model/kmeans_optimizer.py (Clustering)",
    code: `scaler = StandardScaler()
X_scaled = scaler.fit_transform(metrics_df[["Return", "Volatility"]])

# Optimal K=4 verified via Elbow Curve & Silhouette Score
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
metrics_df["Cluster"] = kmeans.fit_predict(X_scaled)`
  },
  {
    name: "feat/portfolio-optimizer",
    status: "Merged into main",
    commit: "d10e44f — Cross-cluster selection & inverse-volatility weighting",
    file: "model/kmeans_optimizer.py (Optimization)",
    code: `# Select top 4 risk-adjusted stocks per cluster to eliminate sector bias
selected_frames = [
    metrics_df[metrics_df["Cluster"] == c].sort_values("Sharpe", ascending=False).head(4)
    for c in range(OPTIMAL_K)
]
selected_df = pd.concat(selected_frames)

# Inverse-volatility weights to reduce overall portfolio variance (~15% reduction)
inv_vol = 1.0 / selected_df["Volatility"].values
opt_weights = inv_vol / inv_vol.sum()`
  }
];

function initBranches() {
  const pillsContainer = document.getElementById("branch-pills");
  const metaBox = document.getElementById("branch-meta");
  const codeBox = document.getElementById("code-display");

  function renderBranch(branch) {
    metaBox.innerHTML = `
      <div><strong>Branch:</strong> <code>${branch.name}</code> &middot; <strong>File:</strong> ${branch.file}</div>
      <div><strong>Commit:</strong> ${branch.commit} (${branch.status})</div>
    `;
    codeBox.textContent = branch.code;
  }

  GIT_BRANCHES.forEach((branch, index) => {
    const btn = document.createElement("button");
    btn.className = "branch-btn" + (index === 0 ? " active" : "");
    btn.textContent = branch.name;
    btn.addEventListener("click", () => {
      document.querySelectorAll(".branch-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderBranch(branch);
    });
    pillsContainer.appendChild(btn);
  });

  renderBranch(GIT_BRANCHES[0]);
}

// -----------------------------
// Load Portfolio Data & Render Charts
// -----------------------------
async function loadDashboard() {
  const res = await fetch("data/portfolio_data.json");
  const data = await res.json();

  const b1 = data.baskets.nifty50_baseline;
  const b2 = data.baskets.kmeans_diversified;
  const delta = data.baskets.delta;

  // Populate KPIs
  document.getElementById("b1-vol").textContent = `${b1.volatility_pct}%`;
  document.getElementById("b1-sharpe").textContent = b1.sharpe_ratio.toFixed(2);
  document.getElementById("b2-vol").textContent = `${b2.volatility_pct}%`;
  document.getElementById("b2-sharpe").textContent = b2.sharpe_ratio.toFixed(2);
  const volDelta = delta.volatility_reduction_pct;
document.getElementById("delta-vol").textContent =
  volDelta >= 0 ? `-${volDelta}%` : `+${Math.abs(volDelta)}%`;
  document.getElementById("delta-sharpe").textContent = `+${delta.sharpe_gain.toFixed(2)}`;

  // Chart 1: Volatility & Return Comparison
  new Chart(document.getElementById("volReturnChart"), {
    type: "bar",
    data: {
      labels: ["Nifty 50 (Equal-Weight)", "K-Means Diversified"],
      datasets: [
        {
          label: "Annualized Volatility (%)",
          data: [b1.volatility_pct, b2.volatility_pct],
          backgroundColor: ["#94a3b8", "#1e3a8a"]
        },
        {
          label: "Annualized Return (%)",
          data: [b1.annual_return_pct, b2.annual_return_pct],
          backgroundColor: ["#cbd5e1", "#10b981"]
        }
      ]
    },
    options: { responsive: true }
  });

  // Chart 2: Sharpe Ratio Comparison
  new Chart(document.getElementById("sharpeChart"), {
    type: "bar",
    data: {
      labels: ["Nifty 50 (Equal-Weight)", "K-Means Diversified"],
      datasets: [
        {
          label: "Sharpe Ratio",
          data: [b1.sharpe_ratio, b2.sharpe_ratio],
          backgroundColor: ["#94a3b8", "#059669"],
          barThickness: 54
        }
      ]
    },
    options: {
      responsive: true,
      scales: { y: { beginAtZero: true } }
    }
  });

  const CLUSTER_NAMES = {
    0: "Low-Risk Defensive",
    1: "Balanced Core",
    2: "Moderate Growth",
    3: "High-Growth / High-Vol"
  };

  // Chart 3: K-Means Cluster Scatter Plot
  const colors = ["#2563eb", "#10b981", "#f59e0b", "#8b5cf6"];
  const clusterGroups = [0, 1, 2, 3].map((c) => ({
    label: `Cluster ${c}`,
    data: data.stocks
      .filter((s) => s.cluster === c)
      .map((s) => ({ x: s.volatility_pct, y: s.return_pct, ticker: s.ticker })),
    backgroundColor: colors[c],
    pointRadius: 6
  }));

  new Chart(document.getElementById("clusterScatterChart"), {
    type: "scatter",
    data: { datasets: clusterGroups },
    options: {
      responsive: true,
      plugins: {
        tooltip: {
          callbacks: {
            label: (ctx) => {
              const p = ctx.raw;
              return `${p.ticker} — Vol: ${p.x}%, Ret: ${p.y}%`;
            }
          }
        }
      },
      scales: {
        x: { title: { display: true, text: "Annualized Volatility (%)" } },
        y: { title: { display: true, text: "Annualized Return (%)" } }
      }
    }
  });

  // Chart 4: Elbow Method
  new Chart(document.getElementById("elbowChart"), {
    type: "line",
    data: {
      labels: data.elbow_curve.map((e) => `K=${e.k}`),
      datasets: [
        {
          label: "Inertia (WCSS)",
          data: data.elbow_curve.map((e) => e.inertia),
          borderColor: "#1e3a8a",
          backgroundColor: "rgba(30, 58, 138, 0.1)",
          fill: true,
          tension: 0.25
        }
      ]
    },
    options: { responsive: true }
  });

// Populate Holdings Table
  const tbody = document.getElementById("holdings-body");
  tbody.innerHTML = data.selected_portfolio
    .map(
      (s) => `
      <tr>
        <td><strong>${s.ticker}</strong></td>
        <td>${s.universe}</td>
        <td>${CLUSTER_NAMES[s.cluster]}</td>
        <td>${s.return_pct}%</td>
        <td>${s.volatility_pct}%</td>
        <td>${s.sharpe}</td>
        <td><strong>${s.weight_pct}%</strong></td>
      </tr>`
    )
    .join("");
}

initBranches();
loadDashboard();