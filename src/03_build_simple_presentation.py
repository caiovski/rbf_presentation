"""
03_build_simple_presentation.py
Versao SIMPLIFICADA e SUPER DIDATICA da apresentacao de Redes Neurais RBF:
  - 3 graficos limpos e autoexplicativos (zero ROC confuso, zero escala logaritmica)
  - 12 slides principais (15 min com calma) + 2 slides de backup (B1 e B2)
  - Zero equacoes matriciais assustadoras — foco total em intuicao visual e clareza
"""

import base64
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "figures"
RES_DIR = BASE_DIR / "results"
OUT_PDF = BASE_DIR / "apresentacao_rbf.pdf"
SCRATCH = Path(tempfile.gettempdir()) / "projeto_rbf_simple"
SCRATCH.mkdir(parents=True, exist_ok=True)

# Importa RBFNetwork e funcoes do script principal para usar exatamente os mesmos dados reais
import sys
sys.path.insert(0, str(BASE_DIR / "src"))
from importlib.util import spec_from_file_location, module_from_spec
_spec = spec_from_file_location("exp", BASE_DIR / "src" / "01_rbf_experiments.py")
_exp = module_from_spec(_spec)
_spec.loader.exec_module(_exp)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 240,
})


def make_simple_charts():
    # ------------------------------------------------------------------
    # GRAFICO 1: Por que uma reta falha e a RBF acerta (Circulos 2D)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(7)
    n_pts = 200
    angles = rng.uniform(0, 2 * np.pi, n_pts)
    r_in = rng.normal(0.55, 0.14, n_pts // 2)
    r_out = rng.normal(1.55, 0.16, n_pts // 2)
    X_in = np.c_[r_in * np.cos(angles[:n_pts // 2]), r_in * np.sin(angles[:n_pts // 2])]
    X_out = np.c_[r_out * np.cos(angles[n_pts // 2:]), r_out * np.sin(angles[n_pts // 2:])]
    X_2d = np.vstack([X_in, X_out])
    y_2d = np.array([1] * (n_pts // 2) + [0] * (n_pts // 2))

    lr = LogisticRegression().fit(X_2d, y_2d)
    acc_lin = float((lr.predict(X_2d) == y_2d).mean())
    rbf = _exp.RBFNetwork(n_centers=8, sigma_mode="haykin", sigma_scale=1.0, reg_lambda=1e-2, seed=42).fit(X_2d, y_2d)
    acc_rbf = float(((rbf.predict_score(X_2d) >= 0.5).astype(int) == y_2d).mean())

    gx, gy = np.meshgrid(np.linspace(-2.2, 2.2, 180), np.linspace(-2.2, 2.2, 180))
    grid = np.c_[gx.ravel(), gy.ravel()]
    zz_lin = lr.predict_proba(grid)[:, 1].reshape(gx.shape)
    zz_rbf = rbf.predict_score(grid).reshape(gx.shape)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))

    # Esquerda: Modelo Linear (falha)
    ax = axes[0]
    ax.contourf(gx, gy, zz_lin, levels=[0, 0.5, 1], colors=["#dbeafe", "#fee2e2"], alpha=0.55)
    ax.contour(gx, gy, zz_lin, levels=[0.5], colors=["#dc2626"], linestyles="--", linewidths=2.5)
    ax.scatter(X_out[:, 0], X_out[:, 1], s=28, c="#1d4ed8", edgecolor="white", lw=0.5, label="Grupo Azul (fora)")
    ax.scatter(X_in[:, 0], X_in[:, 1], s=30, c="#dc2626", edgecolor="white", lw=0.5, label="Grupo Vermelho (centro)")
    ax.set_title(f"Modelo Comum (Linha Reta): {acc_lin*100:.0f}% de acerto", color="#b91c1c")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2)
    ax.legend(loc="upper right", fontsize=8.8, frameon=True)
    ax.text(0, -2.02, "Nenhuma linha reta consegue cercar o grupo do meio!",
            ha="center", fontsize=9.2, fontweight="bold", color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#fecaca"))

    # Direita: Rede RBF (acerta 100%)
    ax = axes[1]
    ax.contourf(gx, gy, zz_rbf, levels=[0, 0.5, 1], colors=["#dbeafe", "#fee2e2"], alpha=0.55)
    ax.contour(gx, gy, zz_rbf, levels=[0.5], colors=["#0f766e"], linewidths=2.8)
    ax.scatter(X_out[:, 0], X_out[:, 1], s=28, c="#1d4ed8", edgecolor="white", lw=0.5, label="Grupo Azul (fora)")
    ax.scatter(X_in[:, 0], X_in[:, 1], s=30, c="#dc2626", edgecolor="white", lw=0.5, label="Grupo Vermelho (centro)")
    c_orig = rbf.centers_ * rbf.std_ + rbf.mean_
    ax.scatter(c_orig[:, 0], c_orig[:, 1], s=110, marker="*", c="#f59e0b", edgecolor="#0f172a", lw=0.9, zorder=6, label="Centros da RBF")
    ax.set_title(f"Rede Neural RBF (Região Circular): {acc_rbf*100:.0f}% de acerto!", color="#0f766e")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2)
    ax.legend(loc="upper right", fontsize=8.8, frameon=True)
    ax.text(0, -2.02, "Usando distância até os centros, a RBF cerca o grupo perfeitamente!",
            ha="center", fontsize=9.2, fontweight="bold", color="#065f46",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#a7f3d0"))

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_simple_1_circulos.png", dpi=240, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # GRAFICO 2: Barras horizontais super limpas (Resultados 2026)
    # ------------------------------------------------------------------
    m = json.loads((RES_DIR / "metricas_rbf.json").read_text(encoding="utf-8"))
    r26 = m["metrics_2026_oot"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1))
    labels = ["Fórmula do INPE\n(padrão atual)", "Modelo Linear\n(linha reta)", "Nossa Rede RBF\n(3 variáveis)", "Nossa Rede RBF\n(9 variáveis)"]
    colors = ["#94a3b8", "#f59e0b", "#38bdf8", "#0f766e"]

    # Painel esquerdo: Dias de fogo avisados (Sensibilidade)
    ax = axes[0]
    vals1 = [
        r26["inpe_det_op040"]["recall"] * 100,
        r26["linear_9vars"]["recall"] * 100,
        r26["rbf_3vars"]["recall"] * 100,
        r26["rbf_9vars"]["recall"] * 100,
    ]
    bars = ax.barh(labels, vals1, color=colors, height=0.58, edgecolor="none")
    for b, v in zip(bars, vals1):
        ax.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%".replace(".", ","),
                va="center", fontsize=11.5, fontweight="bold", color="#0f172a")
    ax.set_xlim(0, 100)
    ax.set_xlabel("% de dias com fogo que o modelo conseguiu avisar")
    ax.set_title("Dias de Fogo Detectados (2026)")
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    # Painel direito: Nota geral de equilíbrio (F1-Score em %)
    ax = axes[1]
    vals2 = [
        r26["inpe_det_op040"]["f1"] * 100,
        r26["linear_9vars"]["f1"] * 100,
        r26["rbf_3vars"]["f1"] * 100,
        r26["rbf_9vars"]["f1"] * 100,
    ]
    bars = ax.barh(labels, vals2, color=colors, height=0.58, edgecolor="none")
    for b, v in zip(bars, vals2):
        ax.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%".replace(".", ","),
                va="center", fontsize=11.5, fontweight="bold", color="#0f172a")
    ax.set_xlim(0, 92)
    ax.set_xlabel("Equilíbrio entre avisar o fogo e evitar alarme falso (F1)")
    ax.set_title("Equilíbrio Geral de Acertos (2026)")
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_simple_2_barras_2026.png", dpi=240, bbox_inches="tight")
    plt.close()

    # ------------------------------------------------------------------
    # GRAFICO 3: Estudo de caso limpo — Pacaja (PA) em Outubro/2026
    # ------------------------------------------------------------------
    d25 = _exp.add_features(pd.read_csv(DATA_DIR / "dataset_diario_amazonia_2025.csv"))
    d26 = _exp.add_features(pd.read_csv(DATA_DIR / "dataset_diario_amazonia_2026_jan_out.csv"))
    feats_9 = m["dataset"]["feats_9"]
    hp = m["chosen_rbf9_hyperparams"]
    rbf9 = _exp.RBFNetwork(n_centers=hp["K"], sigma_mode="haykin", sigma_scale=hp["sigma_scale"],
                           reg_lambda=hp["reg_lambda"], seed=42).fit(d25[feats_9].values, d25["fogo_25km"].values.astype(int))
    d26["rbf9"] = rbf9.predict_score(d26[feats_9].values)
    d26["inpe_det"] = _exp.compute_inpe_rf(d26)
    d26["dia"] = pd.to_datetime(d26["date"]).dt.day

    sub = d26[(d26["mes"] == 10) & (d26["wmo"] == "A210")].sort_values("dia")
    thr = m["metrics_2025_cv5"]["rbf_9vars"]["opt_threshold"]

    fig, ax = plt.subplots(figsize=(11.5, 4.3))
    ax2 = ax.twinx()

    ax.bar(sub["dia"], sub["n_focos_25km"], color="#fca5a5", alpha=0.72, width=0.72, label="Focos reais de fogo no dia")
    ax2.plot(sub["dia"], sub["rbf9"] * 100, "-o", color="#0f766e", linewidth=2.8, markersize=5, label="Alerta da Rede RBF (%)")
    ax2.plot(sub["dia"], sub["inpe_det"] * 100, "--s", color="#475569", linewidth=1.8, markersize=4, label="Alerta padrão INPE (%)")
    ax2.axhline(thr * 100, color="#d97706", linestyle=":", linewidth=1.8, label=f"Linha de alerta ligado ({thr*100:.0f}%)")

    # Setas autoexplicativas (o Caio so precisa ler!)
    d19_inpe = float(sub.loc[sub["dia"] == 19, "inpe_det"].values[0]) * 100
    d20_rbf = float(sub.loc[sub["dia"] == 20, "rbf9"].values[0]) * 100
    ax2.annotate("Dia 19: chuva isolada!\nAlerta do INPE despenca\npara quase zero",
                 xy=(19, d19_inpe + 2), xytext=(11.2, 20),
                 fontsize=9.2, fontweight="bold", color="#334155",
                 bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#94a3b8"),
                 arrowprops=dict(arrowstyle="->", color="#334155", lw=1.6))

    ax2.annotate("Rede RBF mantém o alerta ligado!\nNos dias 21–24 o fogo volta forte\n(até 148 focos num único dia)",
                 xy=(20, d20_rbf), xytext=(21.5, 46),
                 fontsize=9.2, fontweight="bold", color="#065f46",
                 bbox=dict(boxstyle="round,pad=0.35", fc="#ecfdf5", ec="#0f766e"),
                 arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.6))

    ax.set_title("Exemplo Real: Pacajá (PA) na Crise de Outubro de 2026")
    ax.set_xlabel("Dia do mês de Outubro de 2026")
    ax.set_ylabel("Quantidade de focos de calor no dia", color="#b91c1c")
    ax2.set_ylabel("Nível de Alerta de Risco (0% a 100%)", color="#0f766e")
    ax2.set_ylim(-2, 124)
    ax2.spines["top"].set_visible(False)
    ax.set_xticks(range(1, 32, 2))
    ax.grid(axis="y", linestyle="--", alpha=0.25)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=8.8, frameon=True, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_simple_3_pacaja_out2026.png", dpi=240, bbox_inches="tight")
    plt.close()
    print("3 graficos simplificados gerados com sucesso!")


def find_browser():
    for c in [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError("Chrome/Edge nao encontrado.")


def img_uri(name):
    with open(FIG_DIR / name, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode("ascii")


def build_simple_html():
    m = json.loads((RES_DIR / "metricas_rbf.json").read_text(encoding="utf-8"))
    f1 = img_uri("fig_simple_1_circulos.png")
    f2 = img_uri("fig_simple_2_barras_2026.png")
    f3 = img_uri("fig_simple_3_pacaja_out2026.png")

    r25 = m["metrics_2025_cv5"]
    r26 = m["metrics_2026_oot"]
    roct = m["metrics_oct2026_crisis"]

    html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8" />
<title>Redes Neurais RBF — Apresentação Didática</title>
<style>
  @page {{ size: 29.7cm 16.7cm; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif;
    color: #0f172a;
    background: #ffffff;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .slide {{
    width: 29.7cm;
    height: 16.7cm;
    position: relative;
    overflow: hidden;
    page-break-after: always;
    break-after: page;
    background: #f8fafc;
    display: flex;
    flex-direction: column;
  }}
  .slide:last-child {{ page-break-after: auto; break-after: auto; }}

  /* CAPA */
  .slide.cover {{
    background: linear-gradient(135deg, #0f172a 0%, #134e4a 60%, #0f766e 100%);
    color: #ffffff;
    padding: 1.5cm 1.8cm;
    justify-content: space-between;
  }}
  .cover-tag {{
    display: inline-block;
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,255,255,0.28);
    padding: 6px 16px;
    border-radius: 999px;
    font-size: 11.5pt;
    font-weight: 600;
    color: #ccfbf1;
  }}
  .cover-title {{
    font-size: 31pt;
    font-weight: 800;
    line-height: 1.15;
    margin: 18px 0 14px 0;
  }}
  .cover-sub {{
    font-size: 15.5pt;
    color: #e2e8f0;
    line-height: 1.4;
    max-width: 23cm;
  }}
  .cover-footer {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    border-top: 1px solid rgba(255,255,255,0.22);
    padding-top: 16px;
    font-size: 11.5pt;
    color: #e2e8f0;
    line-height: 1.55;
  }}
  .cover-footer strong {{ color: #ffffff; }}

  /* CABECALHO */
  .header {{
    background: #0f172a;
    color: #ffffff;
    padding: 0.45cm 1.1cm;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 4px solid #0f766e;
    flex-shrink: 0;
  }}
  .header.backup {{ background: #1e293b; border-bottom-color: #d97706; }}
  .kicker {{
    font-size: 8.8pt;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #5eead4;
    font-weight: 700;
    margin-bottom: 2px;
    display: block;
  }}
  .header.backup .kicker {{ color: #fbbf24; }}
  .h-title {{ font-size: 17.5pt; font-weight: 800; line-height: 1.15; }}
  .badge {{
    background: rgba(255,255,255,0.12);
    padding: 4px 12px;
    border-radius: 6px;
    font-size: 9.8pt;
    font-weight: 600;
    color: #cbd5e1;
    white-space: nowrap;
  }}

  /* CORPO E RODAPE */
  .body {{
    flex: 1;
    padding: 0.55cm 1.1cm 0.35cm 1.1cm;
    display: flex;
    flex-direction: column;
    gap: 0.38cm;
  }}
  .footer {{
    height: 0.72cm;
    padding: 0 1.1cm;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 8.8pt;
    color: #64748b;
    border-top: 1px solid #e2e8f0;
    background: #ffffff;
    flex-shrink: 0;
  }}
  .footer strong {{ color: #0f766e; }}

  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.55cm; }}
  .grid-2-wide {{ display: grid; grid-template-columns: 1.2fr 0.8fr; gap: 0.55cm; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.48cm; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.42cm; }}

  .card {{
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.45cm 0.52cm;
    box-shadow: 0 2px 6px rgba(15,23,42,0.04);
  }}
  .card.accent {{ border-left: 5px solid #0f766e; }}
  .card.blue {{ border-left: 5px solid #0284c7; background: #f0f9ff; border-color: #bae6fd; }}
  .card.amber {{ border-left: 5px solid #d97706; background: #fffbeb; border-color: #fde68a; }}
  .card.red {{ border-left: 5px solid #dc2626; background: #fef2f2; border-color: #fecaca; }}
  .card.green {{ border-left: 5px solid #059669; background: #ecfdf5; border-color: #a7f3d0; }}

  .card h3 {{ font-size: 12.6pt; font-weight: 800; color: #0f766e; margin-bottom: 8px; }}
  .card.blue h3 {{ color: #0369a1; }}
  .card.amber h3 {{ color: #b45309; }}
  .card.red h3 {{ color: #b91c1c; }}
  .card.green h3 {{ color: #047857; }}

  p, li {{ font-size: 11.2pt; line-height: 1.42; }}
  ul {{ padding-left: 19px; }}
  li {{ margin-bottom: 6px; }}
  li:last-child {{ margin-bottom: 0; }}

  .kpi {{
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-top: 4px solid #0f766e;
    border-radius: 10px;
    padding: 0.35cm 0.4cm;
    text-align: center;
  }}
  .kpi.blue {{ border-top-color: #0284c7; }}
  .kpi.amber {{ border-top-color: #d97706; }}
  .kpi.red {{ border-top-color: #dc2626; }}
  .kpi-val {{ font-size: 22pt; font-weight: 800; color: #0f172a; line-height: 1.1; }}
  .kpi-lbl {{ font-size: 9.2pt; color: #475569; margin-top: 4px; font-weight: 600; }}

  .formula-big {{
    background: #0f172a;
    color: #ffffff;
    border-radius: 12px;
    padding: 0.5cm 0.7cm;
    text-align: center;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 21pt;
    letter-spacing: 0.5px;
  }}
  .formula-big span.hl-g {{ color: #5eead4; font-weight: bold; }}
  .formula-big span.hl-y {{ color: #fbbf24; font-weight: bold; }}
  .formula-big span.hl-b {{ color: #38bdf8; font-weight: bold; }}

  .fig-wrap {{
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.22cm 0.3cm;
    text-align: center;
    display: flex;
    justify-content: center;
    align-items: center;
  }}
  .fig-wrap img {{
    max-width: 100%;
    max-height: 8.5cm;
    height: auto;
    object-fit: contain;
  }}

  .takeaway {{
    background: #0f766e;
    color: #ffffff;
    border-radius: 9px;
    padding: 0.32cm 0.5cm;
    font-size: 10.8pt;
    font-weight: 600;
    line-height: 1.38;
  }}
  .takeaway.amber {{ background: #b45309; }}

  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 10.2pt;
    background: #ffffff;
    border-radius: 8px;
    overflow: hidden;
  }}
  th {{ background: #0f172a; color: #ffffff; font-weight: 700; text-align: left; padding: 7.5px 10px; }}
  td {{ padding: 7px 10px; border-bottom: 1px solid #e2e8f0; }}
  tr.hl td {{ background: #ecfdf5; font-weight: 700; color: #065f46; }}
  th.num, td.num {{ text-align: right; }}
</style>
</head>
<body>

<!-- SLIDE 1: CAPA -->
<section class="slide cover">
  <div>
    <span class="cover-tag">Laboratório de Inteligência Artificial I • CEFET-MG Campus Varginha</span>
    <h1 class="cover-title">Redes Neurais de Funções de Base Radial (RBF)</h1>
    <p class="cover-sub">Como funcionam na prática e aplicação real na previsão de risco de queimadas na Amazônia (dados de 2025 e 2026)</p>
  </div>

  <div class="grid-3">
    <div style="background:rgba(255,255,255,0.10); border:1px solid rgba(255,255,255,0.22); border-radius:10px; padding:0.38cm 0.48cm;">
      <div style="font-size:9.5pt; color:#5eead4; font-weight:700; text-transform:uppercase;">Tema</div>
      <div style="font-size:12.5pt; font-weight:700; margin-top:4px;">Rede Neural RBF do zero</div>
      <div style="font-size:9.8pt; color:#cbd5e1; margin-top:2px;">Explicação visual e didática</div>
    </div>
    <div style="background:rgba(255,255,255,0.10); border:1px solid rgba(255,255,255,0.22); border-radius:10px; padding:0.38cm 0.48cm;">
      <div style="font-size:9.5pt; color:#5eead4; font-weight:700; text-transform:uppercase;">Dados Reais</div>
      <div style="font-size:12.5pt; font-weight:700; margin-top:4px;">INMET + INPE (Amazônia)</div>
      <div style="font-size:9.8pt; color:#cbd5e1; margin-top:2px;">13.675 dias reais (2025 e 2026)</div>
    </div>
    <div style="background:rgba(255,255,255,0.10); border:1px solid rgba(255,255,255,0.22); border-radius:10px; padding:0.38cm 0.48cm;">
      <div style="font-size:9.5pt; color:#5eead4; font-weight:700; text-transform:uppercase;">Destaque</div>
      <div style="font-size:12.5pt; font-weight:700; margin-top:4px;">96,8% na crise de Out/2026</div>
      <div style="font-size:9.8pt; color:#cbd5e1; margin-top:2px;">419 de 433 dias de fogo avisados</div>
    </div>
  </div>

  <div class="cover-footer">
    <div>
      <strong>Apresentador:</strong> Caio Magalhães Fonseca Arantes<br/>
      <strong>Professores:</strong> Lázaro Eduardo da Silva &amp; Marcelo Corrêa Mussel
    </div>
    <div style="text-align:right;">
      <strong>Bacharelado em Sistemas de Informação</strong><br/>
      Varginha – MG • Dezembro de 2026
    </div>
  </div>
</section>

<!-- SLIDE 2: ROTEIRO -->
<section class="slide">
  <div class="header">
    <div>
      <span class="kicker">Introdução</span>
      <div class="h-title">O que vamos ver nesta apresentação?</div>
    </div>
    <span class="badge">~15 minutos</span>
  </div>
  <div class="body">
    <div class="grid-4">
      <div class="card accent">
        <h3>1. A Ideia da RBF</h3>
        <p>Como a rede funciona por "proximidade" (sem complicação) e por que ela resolve problemas que uma linha reta não resolve.</p>
      </div>
      <div class="card accent">
        <h3>2. Como ela Aprende</h3>
        <p>Os 2 passos simples do treinamento: achar os grupos típicos (centros) e dar a importância (peso) de cada um.</p>
      </div>
      <div class="card accent">
        <h3>3. Teste Real</h3>
        <p>Aplicação em dados reais da Amazônia: aprendendo com o clima de 2025 e prevendo o risco de queimadas em 2026.</p>
      </div>
      <div class="card accent">
        <h3>4. Prós e Contras</h3>
        <p>O cuidado com o número de centros, comparação simples com a rede MLP e conclusões finais.</p>
      </div>
    </div>

    <div class="grid-2" style="margin-top:0.2cm;">
      <div class="card blue">
        <h3>Por que escolher a Rede RBF?</h3>
        <ul>
          <li><b>Rápida para treinar:</b> resolve o aprendizado em menos de 1 segundo, sem precisar de centenas de rodadas.</li>
          <li><b>Fácil de entender:</b> trabalha comparando um dia novo com "exemplos típicos" que ela mesma descobriu.</li>
          <li><b>Ótima para dados do mundo real:</b> funciona muito bem com medidas físicas como temperatura, umidade e chuva.</li>
        </ul>
      </div>
      <div class="card amber">
        <h3>Qual problema real vamos testar?</h3>
        <ul>
          <li><b>Objetivo:</b> olhando o clima do dia (temperatura, umidade, chuva e secura), prever se haverá foco de fogo perto da estação.</li>
          <li><b>Teste justo:</b> a rede aprende <b>só com 2025</b> e depois é testada em <b>2026</b> — dados que ela nunca viu!</li>
          <li><b>Código próprio:</b> rede implementada do zero em Python.</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I</span>
    <span>Slide <strong>2</strong> / 12</span>
  </div>
</section>

<!-- SLIDE 3: O QUE E UMA REDE RBF (ANALOGIA + 3 CAMADAS) -->
<section class="slide">
  <div class="header">
    <div>
      <span class="kicker">Conceito Principal</span>
      <div class="h-title">O que é uma Rede RBF? (Estrutura de 3 Camadas)</div>
    </div>
    <span class="badge">Ideia Intuitiva</span>
  </div>
  <div class="body">
    <div class="grid-2-wide" style="align-items:stretch;">
      <div class="card" style="display:flex; flex-direction:column; justify-content:center; align-items:center;">
        <svg viewBox="0 0 600 280" width="100%" style="max-height:8.3cm;">
          <g stroke="#94a3b8" stroke-width="1.3" opacity="0.7">
            <line x1="95" y1="65" x2="265" y2="55"/><line x1="95" y1="65" x2="265" y2="140"/><line x1="95" y1="65" x2="265" y2="225"/>
            <line x1="95" y1="140" x2="265" y2="55"/><line x1="95" y1="140" x2="265" y2="140"/><line x1="95" y1="140" x2="265" y2="225"/>
            <line x1="95" y1="215" x2="265" y2="55"/><line x1="95" y1="215" x2="265" y2="140"/><line x1="95" y1="215" x2="265" y2="225"/>
          </g>
          <g stroke="#0f766e" stroke-width="2.4">
            <line x1="355" y1="55" x2="480" y2="140"/>
            <line x1="355" y1="140" x2="480" y2="140"/>
            <line x1="355" y1="225" x2="480" y2="140"/>
          </g>
          <text x="80" y="22" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#334155">1. Entrada</text>
          <text x="305" y="22" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#0f766e">2. Camada Oculta (Centros)</text>
          <text x="515" y="22" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#0369a1">3. Saída</text>

          <rect x="28" y="47" width="104" height="34" rx="8" fill="#e2e8f0" stroke="#334155" stroke-width="1.8"/>
          <text x="80" y="69" text-anchor="middle" font-size="11.5" font-weight="bold" fill="#0f172a">Temperatura</text>
          <rect x="28" y="123" width="104" height="34" rx="8" fill="#e2e8f0" stroke="#334155" stroke-width="1.8"/>
          <text x="80" y="145" text-anchor="middle" font-size="11.5" font-weight="bold" fill="#0f172a">Umidade</text>
          <rect x="28" y="198" width="104" height="34" rx="8" fill="#e2e8f0" stroke="#334155" stroke-width="1.8"/>
          <text x="80" y="220" text-anchor="middle" font-size="11.5" font-weight="bold" fill="#0f172a">Secura / Chuva</text>

          <rect x="242" y="34" width="126" height="42" rx="20" fill="#fee2e2" stroke="#dc2626" stroke-width="2"/>
          <text x="305" y="53" text-anchor="middle" font-size="11" font-weight="bold" fill="#991b1b">Centro 1</text>
          <text x="305" y="68" text-anchor="middle" font-size="9.5" fill="#7f1d1d">"Dia muito seco"</text>

          <rect x="242" y="119" width="126" height="42" rx="20" fill="#fef3c7" stroke="#d97706" stroke-width="2"/>
          <text x="305" y="138" text-anchor="middle" font-size="11" font-weight="bold" fill="#92400e">Centro 2</text>
          <text x="305" y="153" text-anchor="middle" font-size="9.5" fill="#78350f">"Clima moderado"</text>

          <rect x="242" y="204" width="126" height="42" rx="20" fill="#dbeafe" stroke="#2563eb" stroke-width="2"/>
          <text x="305" y="223" text-anchor="middle" font-size="11" font-weight="bold" fill="#1e40af">Centro K</text>
          <text x="305" y="238" text-anchor="middle" font-size="9.5" fill="#1e3a8a">"Dia chuvoso"</text>

          <text x="422" y="83" font-size="11" font-weight="bold" fill="#dc2626">Peso +</text>
          <text x="422" y="133" font-size="11" font-weight="bold" fill="#d97706">Peso ~0</text>
          <text x="422" y="204" font-size="11" font-weight="bold" fill="#1d4ed8">Peso &minus;</text>

          <circle cx="515" cy="140" r="36" fill="#e0f2fe" stroke="#0284c7" stroke-width="2.6"/>
          <text x="515" y="136" text-anchor="middle" font-size="12" font-weight="bold" fill="#0f172a">Risco de</text>
          <text x="515" y="153" text-anchor="middle" font-size="12" font-weight="bold" fill="#0369a1">Fogo (%)</text>

          <text x="188" y="270" text-anchor="middle" font-size="10.5" fill="#475569">Mede proximidade até cada centro</text>
          <text x="435" y="270" text-anchor="middle" font-size="10.5" fill="#0f766e" font-weight="bold">Soma ponderada</text>
        </svg>
      </div>

      <div style="display:flex; flex-direction:column; gap:0.35cm;">
        <div class="card accent">
          <h3>A Analogia do "Radar"</h3>
          <p>Imagine cada neurônio da camada oculta como uma <b>antena de radar</b> colocada em um tipo comum de clima.</p>
          <ul style="margin-top:6px;">
            <li>Se o dia atual é <b>parecido</b> com aquele centro → sinal <b>forte (perto de 1)</b>.</li>
            <li>Se o dia atual é <b>diferente</b> → sinal <b>fraco (perto de 0)</b>.</li>
          </ul>
        </div>
        <div class="card blue">
          <h3>Decisão Final (Camada de Saída)</h3>
          <p>Cada centro dá seu "voto" com um <b>peso</b>: centros de clima seco têm peso <b>positivo</b> (sobem o risco) e centros chuvosos têm peso <b>negativo</b> (baixam o risco).</p>
        </div>
      </div>
    </div>

    <div class="takeaway">
      Resumo em 1 frase: a Rede RBF decide por <u>similaridade</u> — ela compara o dado novo com exemplos típicos aprendidos dos dados!
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I</span>
    <span>Slide <strong>3</strong> / 12</span>
  </div>
</section>

<!-- SLIDE 4: POR QUE FUNCIONA (CIRCULOS 2D SIMPLES) -->
<section class="slide">
  <div class="header">
    <div>
      <span class="kicker">Exemplo Visual</span>
      <div class="h-title">Por que uma Rede RBF supera um Modelo Linear Comum?</div>
    </div>
    <span class="badge">56% vs. 100%</span>
  </div>
  <div class="body">
    <div class="fig-wrap">
      <img src="{f1}" alt="Comparação Linear vs RBF em círculos concêntricos" />
    </div>
    <div class="grid-2">
      <div class="card red" style="padding:0.32cm 0.45cm;">
        <p><b>Problema da Linha Reta (esquerda):</b> quando os dados formam um "alvo" (um grupo cercado por outro), nenhuma reta consegue separá-los — o modelo comum acerta só <b>56%</b>.</p>
      </div>
      <div class="card green" style="padding:0.32cm 0.45cm;">
        <p><b>Vantagem da RBF (direita):</b> como ela mede <b>distância radial</b> até os centros (estrelinhas), cria facilmente uma fronteira circular e acerta <b>100%</b> dos pontos!</p>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I</span>
    <span>Slide <strong>4</strong> / 12</span>
  </div>
</section>

<!-- SLIDE 5: A UNICA FORMULA (EXPLICADA PECA POR PECA!) -->
<section class="slide">
  <div class="header">
    <div>
      <span class="kicker">A Base Matemática (Simplificada)</span>
      <div class="h-title">A Função Gaussiana: a "Alma" da Rede RBF</div>
    </div>
    <span class="badge">Sem Complicação</span>
  </div>
  <div class="body">
    <div class="formula-big">
      Ativação = exp( &minus; <span class="hl-g">distância(x, c)</span><sup>2</sup> / (2 &middot; <span class="hl-y">&sigma;</span><sup>2</sup>) )
    </div>

    <div class="grid-3">
      <div class="card accent">
        <h3>1. Distância (x até c)</h3>
        <p>Mede o quão <b>perto ou longe</b> o dia analisado (<b>x</b>) está daquele exemplo típico (<b>c</b>).</p>
        <p style="margin-top:8px; color:#0f766e; font-weight:700;">• Distância = 0 → ativação = 1,0 (máxima!)<br/>• Distância grande → ativação ≈ 0</p>
      </div>
      <div class="card amber">
        <h3>2. Raio de alcance (&sigma;)</h3>
        <p>Controla o <b>tamanho da área de influência</b> de cada centro (a largura do "sino" da Gaussiana).</p>
        <p style="margin-top:8px; color:#b45309; font-weight:700;">• &sigma; muito pequeno: enxerga só o próprio ponto<br/>• &sigma; equilibrado: transição suave</p>
      </div>
      <div class="card blue">
        <h3>3. Saída Final (Risco)</h3>
        <p>Depois que todos os <i>K</i> centros calculam sua ativação, a rede faz uma <b>média ponderada simples</b>:</p>
        <p style="margin-top:8px; color:#0369a1; font-weight:700;">Risco = Soma( peso &times; ativação ) + ajuste</p>
      </div>
    </div>

    <div class="takeaway">
      Dica prática: antes de medir distâncias, colocamos todas as variáveis na mesma escala (padronização) para que uma variável de número grande não "esmague" uma variável de número pequeno!
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I</span>
    <span>Slide <strong>5</strong> / 12</span>
  </div>
</section>

<!-- SLIDE 6: COMO A REDE APRENDE (2 PASSOS SIMPLES) -->
<section class="slide">
  <div class="header">
    <div>
      <span class="kicker">Treinamento Híbrido</span>
      <div class="h-title">Como a Rede RBF Aprende? (Apenas 2 Passos!)</div>
    </div>
    <span class="badge">Treina em &lt; 1 segundo</span>
  </div>
  <div class="body">
    <div class="grid-2" style="align-items:stretch;">
      <div class="card accent">
        <h3>Passo 1 — Achar os Centros (Sem olhar a resposta)</h3>
        <ul>
          <li><b>Etapa não supervisionada:</b> primeiro a rede olha <i>só</i> para o clima (temperatura, umidade, chuva) sem saber ainda onde houve fogo.</li>
          <li><b>Algoritmo K-Means:</b> agrupa automaticamente os dias mais parecidos em <b>K grupos</b> (no nosso caso, <b>K = 40</b> perfis climáticos).</li>
          <li><b>Resultado:</b> o "meio" de cada grupo vira um <b>centro</b> da RBF, e a distância entre eles define automaticamente o raio <b>&sigma;</b> (regra clássica de Haykin).</li>
        </ul>
      </div>

      <div class="card blue">
        <h3>Passo 2 — Achar os Pesos (Olhando a resposta real)</h3>
        <ul>
          <li><b>Etapa supervisionada:</b> agora sim mostramos para a rede quais dias tiveram fogo (1) e quais não tiveram (0).</li>
          <li><b>Ajuste direto (Mínimos Quadrados):</b> o computador calcula os melhores pesos de uma só vez, resolvendo um sistema linear direto — <b>sem precisar de 500 rodadas de tentativa e erro!</b></li>
          <li><b>Proteção extra:</b> usamos uma pequena penalidade (regularização) para os pesos não ficarem exagerados.</li>
        </ul>
      </div>
    </div>

    <div class="takeaway">
      Grande vantagem do treinamento em 2 passos: como o Passo 2 é uma conta linear direta, ele sempre acha a melhor combinação de pesos em menos de 1 segundo!
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I</span>
    <span>Slide <strong>6</strong> / 12</span>
  </div>
</section>

<!-- SLIDE 7: DADOS REAIS DA AMAZONIA -->
<section class="slide">
  <div class="header">
    <div>
      <span class="kicker">Estudo de Caso Real</span>
      <div class="h-title">Nossa Base de Dados: Queimadas na Amazônia (2025 → 2026)</div>
    </div>
    <span class="badge">INMET + INPE</span>
  </div>
  <div class="body">
    <div class="grid-4">
      <div class="kpi">
        <div class="kpi-val">7.070</div>
        <div class="kpi-lbl">Dias de 2025 usados para TREINAR (20 estações)</div>
      </div>
      <div class="kpi blue">
        <div class="kpi-val">6.605</div>
        <div class="kpi-lbl">Dias de 2026 usados para TESTAR (22 estações)</div>
      </div>
      <div class="kpi amber">
        <div class="kpi-val">25 km</div>
        <div class="kpi-lbl">Raio ao redor da estação para contar focos</div>
      </div>
      <div class="kpi red">
        <div class="kpi-val">~27%</div>
        <div class="kpi-lbl">Dos dias tiveram foco de calor perto da estação</div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card accent">
        <h3>O que a Rede RBF recebeu de entrada?</h3>
        <ul>
          <li><b>Calor:</b> Temperatura máxima e temperatura média do dia.</li>
          <li><b>Umidade:</b> Umidade mínima e umidade média do ar.</li>
          <li><b>Chuva e Seca:</b> Chuva do dia, Dias Sem Chuva e índice de Secura Acumulada (PSE).</li>
          <li><b>Época do ano:</b> Mês do ano (representado de forma circular para Dezembro ficar vizinho de Janeiro).</li>
        </ul>
      </div>

      <div class="card blue">
        <h3>Por que esse teste é tão confiável?</h3>
        <ul>
          <li><b>Zero "cola" (teste cego no futuro):</b> a rede aprendeu tudo apenas com <b>2025</b> e depois congelamos 100% dela para prever <b>2026</b>.</li>
          <li><b>Cidades inéditas:</b> em 2026 entraram estações que nem existiam no treino (como Parintins/AM e Cacoal/RO).</li>
          <li><b>Comparação justa:</b> testamos nossa RBF contra a <b>fórmula oficial do INPE</b> e contra um <b>modelo linear</b>.</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I</span>
    <span>Slide <strong>7</strong> / 12</span>
  </div>
</section>

<!-- SLIDE 8: RESULTADOS EM 2026 (BARRAS HORIZONTAIS SUPER LIMPAS) -->
<section class="slide">
  <div class="header">
    <div>
      <span class="kicker">Resultados no Teste Cego (Jan–Out/2026)</span>
      <div class="h-title">Quanto a Rede RBF Acertou nos Dados Inéditos de 2026?</div>
    </div>
    <span class="badge">6.605 dias testados</span>
  </div>
  <div class="body">
    <div class="fig-wrap">
      <img src="{f2}" alt="Comparativo de barras em 2026" />
    </div>
    <div class="grid-3">
      <div class="card green" style="padding:0.32cm 0.42cm;">
        <h3>Acertou 81,8% no total</h3>
        <p>Nos 6.605 dias de 2026, a RBF acertou <b>1.417</b> dias com fogo e <b>3.983</b> dias sem fogo.</p>
      </div>
      <div class="card blue" style="padding:0.32cm 0.42cm;">
        <h3>+24,8% sobre o INPE</h3>
        <p>No padrão de alerta do INPE (0,40), ele avisou <b>53,6%</b> dos dias de fogo; nossa RBF avisou <b>78,4%</b>!</p>
      </div>
      <div class="card amber" style="padding:0.32cm 0.42cm;">
        <h3>Melhor que a Linha Reta</h3>
        <p>Mesmo com as mesmas 9 variáveis, a RBF teve <b>melhor equilíbrio geral (70,2% vs. 68,3%)</b> e detectou mais fogo.</p>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I</span>
    <span>Slide <strong>8</strong> / 12</span>
  </div>
</section>

<!-- SLIDE 9: ESTUDO DE CASO PACAJA OUTUBRO 2026 (1 GRAFICO GRANDE!) -->
<section class="slide">
  <div class="header">
    <div>
      <span class="kicker">Na Prática • Cenário Extremo</span>
      <div class="h-title">Teste de Fogo Real: Crise de Outubro/2026 em Pacajá (PA)</div>
    </div>
    <span class="badge">96,8% de acerto no mês!</span>
  </div>
  <div class="body">
    <div class="fig-wrap">
      <img src="{f3}" alt="Estudo de caso Pacajá Outubro 2026" />
    </div>
    <div class="grid-2">
      <div class="card green" style="padding:0.3cm 0.45cm;">
        <p><b>O que o gráfico mostra:</b> quando cai uma chuva isolada no dia 19, a fórmula do INPE (tracejada) desliga o alerta perto de zero; a <b>Rede RBF (verde)</b> percebe que o calor e a seca continuam e mantém o alerta ativo!</p>
      </div>
      <div class="card blue" style="padding:0.3cm 0.45cm;">
        <p><b>Resultado em todo o mês de Outubro/2026 (22 cidades):</b> de <b>433</b> dias com foco de fogo, a RBF avisou <b>419 dias (96,8%)</b> — contra apenas <b>296 dias (68,4%)</b> do INPE!</p>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I</span>
    <span>Slide <strong>9</strong> / 12</span>
  </div>
</section>

<!-- SLIDE 10: ESCOLHA DE K (UNDERFITTING vs IDEAL vs OVERFITTING SEM GRAFICO CONFUSO!) -->
<section class="slide">
  <div class="header">
    <div>
      <span class="kicker">Cuidado Essencial na RBF</span>
      <div class="h-title">Quantos Centros (K) Usar? O Equilíbrio Ideal</div>
    </div>
    <span class="badge">Testado na prática!</span>
  </div>
  <div class="body">
    <div class="grid-3" style="align-items:stretch; flex:1;">
      <div class="card amber" style="display:flex; flex-direction:column; justify-content:space-between;">
        <div>
          <h3>Poucos Centros (K = 3)</h3>
          <p style="font-size:10.5pt; color:#92400e; font-weight:700; margin-bottom:8px;">Problema: Simples demais (Underfitting)</p>
          <ul>
            <li>A rede só pode resumir a Amazônia inteira em <b>3 perfis climáticos</b>.</li>
            <li>Falta detalhe para distinguir transições entre seca e chuva.</li>
          </ul>
        </div>
        <div style="background:#fef3c7; border-radius:8px; padding:10px; text-align:center; margin-top:12px;">
          <div style="font-size:9.5pt; color:#92400e; font-weight:700;">Desempenho no teste 2026</div>
          <div style="font-size:18pt; font-weight:800; color:#b45309;">86,2% (abaixo do potencial)</div>
        </div>
      </div>

      <div class="card green" style="display:flex; flex-direction:column; justify-content:space-between; border-width:2px;">
        <div>
          <h3>Medida Certa (K = 40) ✅</h3>
          <p style="font-size:10.5pt; color:#047857; font-weight:700; margin-bottom:8px;">Equilíbrio Ideal (Escolhido em 2025)</p>
          <ul>
            <li>Número suficiente de centros para cobrir os padrões reais do clima.</li>
            <li>Generaliza muito bem quando chegam os dados inéditos de 2026!</li>
          </ul>
        </div>
        <div style="background:#d1fae5; border-radius:8px; padding:10px; text-align:center; margin-top:12px;">
          <div style="font-size:9.5pt; color:#065f46; font-weight:700;">Melhor resultado no teste 2026</div>
          <div style="font-size:18pt; font-weight:800; color:#047857;">88,1% (AUC) • 70,2% (F1)</div>
        </div>
      </div>

      <div class="card red" style="display:flex; flex-direction:column; justify-content:space-between;">
        <div>
          <h3>Centros Demais (K = 250)</h3>
          <p style="font-size:10.5pt; color:#b91c1c; font-weight:700; margin-bottom:8px;">Problema: "Decoreba" (Overfitting)</p>
          <ul>
            <li>A rede cria tantos centros que <b>decora</b> o ruído específico de 2025 (sobe para 88,5% no treino).</li>
            <li>Quando chegam os dados novos de 2026, o desempenho <b>despenca</b>!</li>
          </ul>
        </div>
        <div style="background:#fee2e2; border-radius:8px; padding:10px; text-align:center; margin-top:12px;">
          <div style="font-size:9.5pt; color:#991b1b; font-weight:700;">Desempenho no teste 2026</div>
          <div style="font-size:18pt; font-weight:800; color:#b91c1c;">Cai para 84,8%!</div>
        </div>
      </div>
    </div>

    <div class="takeaway">
      Mesma lógica vale para o raio &sigma;: muito pequeno = centros isolados que não conversam (decoreba); na medida certa = transições suaves entre um perfil climático e outro!
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I</span>
    <span>Slide <strong>10</strong> / 12</span>
  </div>
</section>

<!-- SLIDE 11: RBF vs MLP (TABELA SIMPLES E DIRETA) -->
<section class="slide">
  <div class="header">
    <div>
      <span class="kicker">Comparação com Outra Rede Clássica</span>
      <div class="h-title">Rede RBF vs. Rede MLP: Qual a Diferença?</div>
    </div>
    <span class="badge">Quando usar cada uma</span>
  </div>
  <div class="body">
    <table>
      <thead>
        <tr>
          <th style="width:22%;">Critério</th>
          <th style="width:39%;">Rede RBF</th>
          <th style="width:39%;">Rede MLP (Backpropagation)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><b>Como decide</b></td>
          <td><b>Local:</b> compara a distância até centros específicos ("exemplos típicos").</td>
          <td><b>Global:</b> corta todo o espaço com vários planos/retas combinados.</td>
        </tr>
        <tr>
          <td><b>Velocidade de treino</b></td>
          <td><b>Muito rápida:</b> 2 passos diretos (K-Means + ajuste linear, &lt; 1s).</td>
          <td><b>Mais lenta:</b> precisa de dezenas ou centenas de épocas ajustando pesos aos poucos.</td>
        </tr>
        <tr>
          <td><b>Facilidade de entender</b></td>
          <td><b>Maior:</b> dá para olhar onde estão os centros e o peso de cada perfil.</td>
          <td><b>Menor ("caixa-preta"):</b> difícil saber o papel de cada neurônio interno.</td>
        </tr>
        <tr>
          <td><b>Ponto fraco</b></td>
          <td>Perde força quando há <b>milhares de variáveis</b> (ex.: imagens em alta resolução).</td>
          <td>Pode cair em soluções subótimas e exige mais ajuste de taxa de aprendizado.</td>
        </tr>
        <tr class="hl">
          <td><b>Melhor uso</b></td>
          <td><b>Dados tabulares e físicos</b> (clima, sensores, medições) com até dezenas de variáveis.</td>
          <td><b>Imagens, áudio, texto</b> e problemas com centenas/milhares de variáveis.</td>
        </tr>
      </tbody>
    </table>

    <div class="takeaway" style="margin-top:0.2cm;">
      Moral da história: não existe uma rede "melhor para tudo" — para previsão com 9 variáveis climáticas reais, a RBF é rápida, precisa e muito bem adequada!
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I</span>
    <span>Slide <strong>11</strong> / 12</span>
  </div>
</section>

<!-- SLIDE 12: CONCLUSOES E OBRIGADO -->
<section class="slide">
  <div class="header">
    <div>
      <span class="kicker">Encerramento</span>
      <div class="h-title">Conclusões, Limitações e Referências</div>
    </div>
    <span class="badge">Obrigado! Perguntas?</span>
  </div>
  <div class="body">
    <div class="grid-2">
      <div class="card green">
        <h3>Principais Conclusões</h3>
        <ul>
          <li>A Rede RBF provou ser <b>simples, rápida e eficiente</b>, separando padrões não lineares sem precisar de treinamento pesado.</li>
          <li>Nos dados reais da Amazônia em <b>2026</b> (sem nunca ter visto esse ano antes), superou o índice padrão do INPE e avisou <b>96,8%</b> dos dias de fogo na crise de outubro.</li>
          <li>Implementada <b>100% do zero em Python</b>, com código auditável e reproduzível.</li>
        </ul>
      </div>

      <div class="card amber">
        <h3>Limitações Honestas</h3>
        <ul>
          <li><b>Só olha o clima:</b> a rede não sabe se alguém colocou fogo intencionalmente ou qual é o tipo de vegetação — por isso ocorrem alguns alarmes em dias muito secos sem foco.</li>
          <li><b>Exige cuidado nos ajustes:</b> é obrigatório normalizar os dados e escolher um bom número de centros (<i>K</i>) para não decorar o treino.</li>
        </ul>
      </div>
    </div>

    <div class="card" style="background:#0f172a; color:#e2e8f0; padding:0.36cm 0.55cm;">
      <div style="font-size:9.5pt; font-weight:700; color:#5eead4; text-transform:uppercase; margin-bottom:4px;">Referências Utilizadas</div>
      <p style="font-size:9.3pt; line-height:1.45; color:#cbd5e1;">
        • Broomhead, D. S. &amp; Lowe, D. (1988). <i>Multivariable functional interpolation and adaptive networks.</i> Complex Systems.<br/>
        • Haykin, S. (2009). <i>Neural Networks and Learning Machines</i> (Cap. 5 — Radial-Basis Function Networks). Pearson.<br/>
        • Setzer, A. W. et al. (2017). <i>Metodologia do Risco de Fogo do Programa Queimadas (INPE).</i> • Bases públicas: INMET e INPE (2025–2026).
      </p>
    </div>

    <div class="takeaway" style="text-align:center; font-size:12pt;">
      Muito obrigado pela atenção! Fico à disposição para perguntas.
    </div>
  </div>
  <div class="footer">
    <span>Caio Magalhães Fonseca Arantes • Laboratório de Inteligência Artificial I (CEFET-MG)</span>
    <span>Slide <strong>12</strong> / 12</span>
  </div>
</section>

<!-- BACKUP B1: TABELA COMPLETA DOS NUMEROS (CASO PERGUNTEM!) -->
<section class="slide">
  <div class="header backup">
    <div>
      <span class="kicker">Slide de Backup B1 • Caso a banca peça números detalhados</span>
      <div class="h-title">Tabela Completa de Métricas (2025 CV-5 e 2026 Fora da Amostra)</div>
    </div>
    <span class="badge">Backup B1</span>
  </div>
  <div class="body">
    <table>
      <thead>
        <tr>
          <th>Modelo Avaliado</th>
          <th class="num">AUC 2025 (CV-5)</th>
          <th class="num">AUC 2026 (Teste)</th>
          <th class="num">F1 2026</th>
          <th class="num">Sensibilidade 2026</th>
          <th class="num">Sensib. Out/2026</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Fórmula Física do INPE (corte padrão 0,40)</td>
          <td class="num">0,830</td>
          <td class="num">0,850</td>
          <td class="num">0,594</td>
          <td class="num">53,6%</td>
          <td class="num">68,4% (296/433)</td>
        </tr>
        <tr>
          <td>Modelo Linear — Regressão Logística (9 vars)</td>
          <td class="num">0,864</td>
          <td class="num">0,885</td>
          <td class="num">0,683</td>
          <td class="num">69,9%</td>
          <td class="num">93,3% (404/433)</td>
        </tr>
        <tr>
          <td>Rede RBF — 3 variáveis (Temp, Umidade, Secura)</td>
          <td class="num">0,856</td>
          <td class="num">0,867</td>
          <td class="num">0,692</td>
          <td class="num">78,4%</td>
          <td class="num">—</td>
        </tr>
        <tr class="hl">
          <td>Rede RBF — 9 variáveis (K = 40, &sigma; = 2,98, &lambda; = 1,0)</td>
          <td class="num">0,872</td>
          <td class="num">0,881</td>
          <td class="num">0,702</td>
          <td class="num">78,4%</td>
          <td class="num">96,8% (419/433)</td>
        </tr>
      </tbody>
    </table>

    <div class="grid-2" style="margin-top:0.2cm;">
      <div class="card blue">
        <h3>Matriz de Confusão da RBF em 2026 (6.605 dias)</h3>
        <ul>
          <li><b>Acertos com fogo (VP):</b> 1.417 dias &nbsp;|&nbsp; <b>Perdidos (FN):</b> 391 dias</li>
          <li><b>Acertos sem fogo (VN):</b> 3.983 dias &nbsp;|&nbsp; <b>Alarmes falsos (FP):</b> 814 dias</li>
          <li><b>Acurácia geral:</b> 81,8% &nbsp;|&nbsp; <b>Especificidade:</b> 83,0%</li>
        </ul>
      </div>
      <div class="card amber">
        <h3>Detalhes técnicos usados na implementação</h3>
        <ul>
          <li><b>Normalização:</b> Z-score calculado somente em 2025 (zero vazamento).</li>
          <li><b>Largura &sigma;:</b> fórmula global de Haykin (2,98); testei também &sigma; local por grupo e deu empate (0,880).</li>
          <li><b>Regularização (&lambda; = 1,0):</b> evita instabilidade numérica na resolução linear.</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Slide de Backup (Arguição) • Redes Neurais RBF</span>
    <span>Backup <strong>B1</strong></span>
  </div>
</section>

<!-- BACKUP B2: COMO O CODIGO FUNCIONA (4 PASSOS LIMPOS) -->
<section class="slide">
  <div class="header backup">
    <div>
      <span class="kicker">Slide de Backup B2 • Caso perguntem sobre o código</span>
      <div class="h-title">Resumo do Código Implementado do Zero (4 Blocos)</div>
    </div>
    <span class="badge">Backup B2</span>
  </div>
  <div class="body">
    <div class="grid-2">
      <div class="card accent">
        <h3>Passo 1 — Padronizar os dados</h3>
        <p>Coloca todas as 9 variáveis na mesma escala usando a média e o desvio padrão de 2025 (evitando que números grandes dominem a distância).</p>
      </div>
      <div class="card accent">
        <h3>Passo 2 — K-Means++ acha os 40 centros</h3>
        <p>Agrupa os 7.070 dias de 2025 em 40 perfis climáticos típicos e calcula o raio <b>&sigma;</b> pela regra de Haykin.</p>
      </div>
      <div class="card blue">
        <h3>Passo 3 — Calcula as ativações Gaussianas</h3>
        <p>Para cada dia, mede a proximidade até cada um dos 40 centros usando a curva Gaussiana (valores entre 0 e 1).</p>
      </div>
      <div class="card blue">
        <h3>Passo 4 — Resolve os pesos de uma vez</h3>
        <p>Usa <code>np.linalg.solve</code> (Mínimos Quadrados com regularização) para encontrar os pesos ótimos em menos de 0,3 segundo!</p>
      </div>
    </div>

    <div class="takeaway amber">
      Código disponível em duas versões: versão principal em Python/NumPy e versão de emergência 100% Python puro (sem nenhuma biblioteca externa — roda direto no Linux Mint com <code>python3 rbf_emergencia_puro.py</code> em ~2,3s!).
    </div>
  </div>
  <div class="footer">
    <span>Slide de Backup (Arguição) • Redes Neurais RBF</span>
    <span>Backup <strong>B2</strong></span>
  </div>
</section>

</body>
</html>
"""
    hp_file = SCRATCH / "apresentacao_rbf_simple.html"
    hp_file.write_text(html, encoding="utf-8")
    return hp_file


def render_pdf(html_path):
    browser = find_browser()
    profile = SCRATCH / "chrome_profile"
    tmp_pdf = SCRATCH / "apresentacao_rbf.pdf"
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--user-data-dir={profile}",
        f"--print-to-pdf={tmp_pdf}",
        "file:///" + str(html_path).replace("\\", "/"),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not tmp_pdf.exists():
        raise RuntimeError(res.stderr)
    shutil.copy2(tmp_pdf, OUT_PDF)
    print(f"PDF simplificado gerado: {OUT_PDF} ({OUT_PDF.stat().st_size / (1024*1024):.2f} MB)")


def main():
    make_simple_charts()
    hp_file = build_simple_html()
    render_pdf(hp_file)


if __name__ == "__main__":
    main()
