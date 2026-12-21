"""Advanced segmentation dashboard — interactive HTML report (Phase 2, item 8).

Builds a self-contained HTML file with:
  * Radar/spider chart comparing the 5 K-Means clusters across 6 dimensions
  * Clustered bar chart: churn rate + MRR side-by-side
  * Scatter plot: avg tenure vs avg monthly charges, bubble = cluster size
  * Sortable segment summary table
  * All charts rendered in-browser via Chart.js (no server needed)

Output: ``dashboard/segmentation_dashboard.html``

    python -m src.segmentation_dashboard
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import config

_DASHBOARD_DIR = config.DASHBOARD_DATA_DIR.parent  # dashboard/


def _load_profiles() -> pd.DataFrame:
    p = config.DASHBOARD_DATA_DIR / "cluster_profiles.csv"
    if not p.exists():
        raise FileNotFoundError(f"cluster_profiles.csv not found at {p}. Run src.segmentation first.")
    return pd.read_csv(p)


def _normalise(series: pd.Series) -> list[float]:
    mn, mx = series.min(), series.max()
    if mx == mn:
        return [0.5] * len(series)
    return ((series - mn) / (mx - mn)).round(3).tolist()


def build_chart_data(profiles: pd.DataFrame) -> dict:
    labels = profiles["cluster_name"].tolist()
    colors = ["#3A6EA5", "#D1495B", "#F4A261", "#2D6A4F", "#9B5DE5"]

    # Radar: 6 normalised dimensions (higher = better health)
    radar_dims = {
        "Avg tenure": profiles["avg_tenure_months"],
        "Avg MRR": profiles["avg_monthly_charges"],
        "Active MRR share": profiles["active_mrr"] / profiles["active_mrr"].sum() * len(profiles),
        "Low churn\n(inverted)": 100 - profiles["churn_rate_pct"],
        "Size share": profiles["customers"] / profiles["customers"].sum() * len(profiles),
        "Autopay rate": profiles["pct_autopay"] if "pct_autopay" in profiles.columns
                        else pd.Series([50.0] * len(profiles)),
    }
    radar_data = {dim: _normalise(vals) for dim, vals in radar_dims.items()}

    return {
        "labels": labels,
        "colors": colors,
        "churn_rate": profiles["churn_rate_pct"].round(1).tolist(),
        "avg_mrr": profiles["avg_monthly_charges"].round(1).tolist(),
        "customers": profiles["customers"].tolist(),
        "avg_tenure": profiles["avg_tenure_months"].round(1).tolist()
            if "avg_tenure_months" in profiles.columns else [0]*len(profiles),
        "active_mrr": profiles["active_mrr"].round(0).tolist(),
        "radar_dims": list(radar_data.keys()),
        "radar_datasets": [
            {"label": lbl, "data": [radar_data[d][i] for d in radar_data], "color": colors[i]}
            for i, lbl in enumerate(labels)
        ],
        "table": profiles.to_dict(orient="records"),
    }


def render_html(data: dict) -> str:
    data_json = json.dumps(data, indent=2)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Customer360 — Segmentation Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  :root {{ --bg:#f8fafc; --card:#fff; --border:#e2e8f0; --text:#1e293b; --muted:#64748b; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ font-family:system-ui,sans-serif; background:var(--bg); color:var(--text); padding:24px; }}
  h1 {{ font-size:1.5rem; margin-bottom:4px; }}
  .subtitle {{ color:var(--muted); font-size:.875rem; margin-bottom:24px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:20px; margin-bottom:24px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:20px; }}
  .card h2 {{ font-size:1rem; margin-bottom:14px; color:var(--muted); font-weight:600; text-transform:uppercase; letter-spacing:.05em; }}
  canvas {{ max-height:300px; }}
  table {{ width:100%; border-collapse:collapse; font-size:.875rem; }}
  th,td {{ padding:8px 12px; text-align:left; border-bottom:1px solid var(--border); }}
  th {{ background:#f1f5f9; font-weight:600; cursor:pointer; }}
  th:hover {{ background:#e2e8f0; }}
  tr:hover {{ background:#f8fafc; }}
  .chip {{ display:inline-block; padding:2px 8px; border-radius:99px; font-size:.75rem; font-weight:600; }}
  .high {{ background:#fee2e2; color:#991b1b; }}
  .low  {{ background:#dcfce7; color:#166534; }}
  .mid  {{ background:#fef9c3; color:#854d0e; }}
</style>
</head>
<body>
<h1>Customer Segmentation Dashboard</h1>
<p class="subtitle">K-Means · k=5 segments · Customer360 Phase 2</p>

<div class="grid">
  <div class="card">
    <h2>Churn rate &amp; avg MRR by segment</h2>
    <canvas id="barChart"></canvas>
  </div>
  <div class="card">
    <h2>Segment health radar</h2>
    <canvas id="radarChart"></canvas>
  </div>
  <div class="card">
    <h2>Tenure vs monthly charges (bubble = size)</h2>
    <canvas id="bubbleChart"></canvas>
  </div>
  <div class="card">
    <h2>Active MRR by segment</h2>
    <canvas id="mrrChart"></canvas>
  </div>
</div>

<div class="card">
  <h2>Segment summary table <span style="font-size:.75rem;color:var(--muted);">(click header to sort)</span></h2>
  <table id="segTable">
    <thead><tr>
      <th onclick="sortTable(0)">Segment</th>
      <th onclick="sortTable(1)">Customers</th>
      <th onclick="sortTable(2)">Churn rate</th>
      <th onclick="sortTable(3)">Avg MRR ($)</th>
      <th onclick="sortTable(4)">Active MRR ($)</th>
    </tr></thead>
    <tbody id="segTbody"></tbody>
  </table>
</div>

<script>
const D = {data_json};

// ── Bar chart ──────────────────────────────────────────────────────────────
new Chart(document.getElementById('barChart'), {{
  type: 'bar',
  data: {{
    labels: D.labels,
    datasets: [
      {{ label: 'Churn rate (%)', data: D.churn_rate, backgroundColor: '#D1495B', yAxisID:'y' }},
      {{ label: 'Avg MRR ($)',    data: D.avg_mrr,    backgroundColor: '#3A6EA5', yAxisID:'y2' }}
    ]
  }},
  options: {{
    responsive:true,
    plugins:{{ legend:{{ position:'top' }} }},
    scales:{{
      y:{{ position:'left', title:{{ display:true, text:'Churn rate (%)' }} }},
      y2:{{ position:'right', grid:{{ drawOnChartArea:false }}, title:{{ display:true, text:'Avg MRR ($)' }} }}
    }}
  }}
}});

// ── Radar chart ────────────────────────────────────────────────────────────
new Chart(document.getElementById('radarChart'), {{
  type: 'radar',
  data: {{
    labels: D.radar_dims,
    datasets: D.radar_datasets.map((s,i) => ({{
      label: s.label,
      data:  s.data,
      borderColor: s.color,
      backgroundColor: s.color + '22',
      pointBackgroundColor: s.color,
      borderWidth: 2
    }}))
  }},
  options: {{ responsive:true, scales:{{ r:{{ min:0, max:1 }} }},
              plugins:{{ legend:{{ position:'right', labels:{{ font:{{ size:11 }} }} }} }} }}
}});

// ── Bubble chart ───────────────────────────────────────────────────────────
new Chart(document.getElementById('bubbleChart'), {{
  type: 'bubble',
  data: {{
    datasets: D.labels.map((lbl,i) => ({{
      label: lbl,
      data: [{{ x:D.avg_tenure[i], y:D.avg_mrr[i], r: Math.sqrt(D.customers[i])/4 }}],
      backgroundColor: D.colors[i] + 'aa',
      borderColor: D.colors[i]
    }}))
  }},
  options: {{
    responsive:true,
    plugins:{{ legend:{{ position:'right', labels:{{ font:{{ size:11 }} }} }} }},
    scales:{{
      x:{{ title:{{ display:true, text:'Avg tenure (months)' }} }},
      y:{{ title:{{ display:true, text:'Avg monthly charges ($)' }} }}
    }}
  }}
}});

// ── MRR donut ──────────────────────────────────────────────────────────────
new Chart(document.getElementById('mrrChart'), {{
  type: 'doughnut',
  data: {{
    labels: D.labels,
    datasets: [{{ data: D.active_mrr, backgroundColor: D.colors }}]
  }},
  options: {{
    responsive:true,
    plugins:{{ legend:{{ position:'right', labels:{{ font:{{ size:11 }} }} }} }}
  }}
}});

// ── Table ──────────────────────────────────────────────────────────────────
const tbody = document.getElementById('segTbody');
D.table.forEach(row => {{
  const rate = parseFloat(row.churn_rate_pct);
  const cls  = rate >= 35 ? 'high' : rate <= 15 ? 'low' : 'mid';
  const tr = `<tr>
    <td>${{row.cluster_name}}</td>
    <td>${{Number(row.customers).toLocaleString()}}</td>
    <td><span class="chip ${{cls}}">${{rate.toFixed(1)}}%</span></td>
    <td>${{Number(row.avg_monthly_charges).toFixed(0)}}</td>
    <td>$${{Number(row.active_mrr).toLocaleString(undefined,{{maximumFractionDigits:0}})}}</td>
  </tr>`;
  tbody.insertAdjacentHTML('beforeend', tr);
}});

let sortDir = {{}};
function sortTable(col) {{
  const rows = Array.from(tbody.querySelectorAll('tr'));
  const dir  = (sortDir[col] = !(sortDir[col]));
  rows.sort((a,b) => {{
    const av = a.cells[col].textContent.replace(/[$,%]/g,'').trim();
    const bv = b.cells[col].textContent.replace(/[$,%]/g,'').trim();
    const an = parseFloat(av), bn = parseFloat(bv);
    if (!isNaN(an)&&!isNaN(bn)) return dir ? an-bn : bn-an;
    return dir ? av.localeCompare(bv) : bv.localeCompare(av);
  }});
  rows.forEach(r => tbody.appendChild(r));
}}
</script>
</body>
</html>"""


def main() -> None:
    profiles = _load_profiles()
    data     = build_chart_data(profiles)
    html     = render_html(data)
    out = _DASHBOARD_DIR / "segmentation_dashboard.html"
    out.write_text(html, encoding="utf-8")
    print(f"Dashboard → {out}  ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
