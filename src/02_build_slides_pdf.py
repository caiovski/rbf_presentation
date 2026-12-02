"""
02_build_slides_pdf.py
Gera apresentacao widescreen 16:9 em PDF (apresentacao_rbf.pdf) via Chrome Headless:
  - 14 slides principais (cronometrados para 15 minutos)
  - 3 slides de backup (B1, B2, B3) para defesa anti-perguntas apos o encerramento
"""

import base64
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = BASE_DIR / "figures"
RES_DIR = BASE_DIR / "results"
OUT_PDF = BASE_DIR / "apresentacao_rbf.pdf"
SCRATCH = Path(tempfile.gettempdir()) / "projeto_rbf_slides"
SCRATCH.mkdir(parents=True, exist_ok=True)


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


def fmt(v, dec=3):
    return f"{v:.{dec}f}".replace(".", ",")


def fmt_pct(v):
    return f"{v*100:.1f}%".replace(".", ",")


def build_html():
    m = json.loads((RES_DIR / "metricas_rbf.json").read_text(encoding="utf-8"))
    f1 = img_uri("fig1_rbf_conceito_2d_1d.png")
    f2 = img_uri("fig2_resultados_roc_comparativo.png")
    f3 = img_uri("fig3_sensibilidade_K_sigma.png")
    f4 = img_uri("fig4_prototipos_centros_rbf.png")
    f5 = img_uri("fig5_crise_outubro_2026_rbf.png")
    f6 = img_uri("fig6_matriz_confusao_e_calibracao.png")

    r25 = m["metrics_2025_cv5"]
    r26 = m["metrics_2026_oot"]
    roct = m["metrics_oct2026_crisis"]
    hp = m["chosen_rbf9_hyperparams"]

    html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8" />
<title>Redes Neurais RBF — Laboratório de IA I</title>
<style>
  @page {{
    size: 29.7cm 16.7cm;
    margin: 0;
  }}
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
  .slide:last-child {{
    page-break-after: auto;
    break-after: auto;
  }}
  /* --- CAPA --- */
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
    letter-spacing: 0.4px;
    color: #ccfbf1;
  }}
  .cover-title {{
    font-size: 30pt;
    font-weight: 800;
    line-height: 1.15;
    margin: 18px 0 14px 0;
    max-width: 24.5cm;
  }}
  .cover-sub {{
    font-size: 15.5pt;
    font-weight: 400;
    color: #e2e8f0;
    line-height: 1.38;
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
    line-height: 1.5;
  }}
  .cover-footer strong {{ color: #ffffff; }}

  /* --- CABECALHO PADRAO --- */
  .header {{
    background: #0f172a;
    color: #ffffff;
    padding: 0.48cm 1.1cm;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 4px solid #0f766e;
    flex-shrink: 0;
  }}
  .header.backup {{
    background: #1e293b;
    border-bottom: 4px solid #d97706;
  }}
  .header-left {{
    display: flex;
    flex-direction: column;
  }}
  .kicker {{
    font-size: 8.8pt;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #5eead4;
    font-weight: 700;
    margin-bottom: 2px;
  }}
  .header.backup .kicker {{ color: #fbbf24; }}
  .h-title {{
    font-size: 16.8pt;
    font-weight: 800;
    line-height: 1.15;
  }}
  .badge {{
    background: rgba(255,255,255,0.12);
    padding: 4px 12px;
    border-radius: 6px;
    font-size: 9.8pt;
    font-weight: 600;
    color: #cbd5e1;
    white-space: nowrap;
  }}

  /* --- CORPO E RODAPE --- */
  .body {{
    flex: 1;
    padding: 0.55cm 1.1cm 0.35cm 1.1cm;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
    gap: 0.35cm;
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

  /* --- LAYOUTS --- */
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.55cm; }}
  .grid-2-wide {{ display: grid; grid-template-columns: 1.25fr 0.75fr; gap: 0.55cm; }}
  .grid-2-narrow {{ display: grid; grid-template-columns: 0.82fr 1.18fr; gap: 0.55cm; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.45cm; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.4cm; }}

  .card {{
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.42cm 0.5cm;
    box-shadow: 0 2px 6px rgba(15,23,42,0.04);
  }}
  .card.accent {{
    border-left: 5px solid #0f766e;
  }}
  .card.amber {{
    border-left: 5px solid #d97706;
    background: #fffbeb;
    border-color: #fde68a;
  }}
  .card.blue {{
    border-left: 5px solid #0284c7;
    background: #f0f9ff;
    border-color: #bae6fd;
  }}
  .card.dark {{
    background: #0f172a;
    color: #f8fafc;
    border-color: #1e293b;
  }}
  .card h3 {{
    font-size: 12.2pt;
    font-weight: 800;
    color: #0f766e;
    margin-bottom: 7px;
  }}
  .card.amber h3 {{ color: #b45309; }}
  .card.blue h3 {{ color: #0369a1; }}
  .card.dark h3 {{ color: #5eead4; }}

  p, li {{
    font-size: 10.6pt;
    line-height: 1.38;
  }}
  ul {{ padding-left: 18px; }}
  li {{ margin-bottom: 5px; }}
  li:last-child {{ margin-bottom: 0; }}

  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.4cm; }}
  .kpi {{
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-top: 4px solid #0f766e;
    border-radius: 9px;
    padding: 0.32cm 0.42cm;
    text-align: center;
  }}
  .kpi.blue {{ border-top-color: #0284c7; }}
  .kpi.amber {{ border-top-color: #d97706; }}
  .kpi.red {{ border-top-color: #dc2626; }}
  .kpi-val {{ font-size: 20pt; font-weight: 800; color: #0f172a; line-height: 1.1; }}
  .kpi-lbl {{ font-size: 8.8pt; color: #475569; margin-top: 4px; font-weight: 600; }}

  .eq-box {{
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #0284c7;
    border-radius: 8px;
    padding: 9px 14px;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 13pt;
    text-align: center;
    color: #0f172a;
    margin: 6px 0;
  }}

  .fig-wrap {{
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.25cm 0.3cm;
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
  }}
  .fig-wrap img {{
    max-width: 100%;
    max-height: 8.6cm;
    height: auto;
    object-fit: contain;
  }}
  .fig-wrap.tall img {{ max-height: 9.3cm; }}
  .fig-wrap.med img {{ max-height: 7.2cm; }}

  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 9.4pt;
    background: #ffffff;
    border-radius: 8px;
    overflow: hidden;
  }}
  th {{
    background: #0f172a;
    color: #ffffff;
    font-weight: 700;
    text-align: left;
    padding: 5.5px 9px;
  }}
  td {{
    padding: 5px 9px;
    border-bottom: 1px solid #e2e8f0;
  }}
  tr.hl td {{
    background: #ecfdf5;
    font-weight: 700;
    color: #065f46;
  }}
  th.num, td.num {{ text-align: right; }}

  .pill {{
    display: inline-block;
    background: #ccfbf1;
    color: #0f766e;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 5px;
    font-size: 9.3pt;
  }}
  .pill.amber {{ background: #fef3c7; color: #92400e; }}
  .pill.blue {{ background: #e0f2fe; color: #0369a1; }}

  pre.code {{
    background: #0f172a;
    color: #e2e8f0;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.9pt;
    line-height: 1.42;
    padding: 0.4cm 0.5cm;
    border-radius: 9px;
    overflow: hidden;
    white-space: pre;
  }}
  .kw {{ color: #38bdf8; font-weight: bold; }}
  .cm {{ color: #94a3b8; font-style: italic; }}
  .fn {{ color: #5eead4; }}
  .num-c {{ color: #fbbf24; }}

  .takeaway {{
    background: #0f766e;
    color: #ffffff;
    border-radius: 8px;
    padding: 0.28cm 0.48cm;
    font-size: 10.3pt;
    font-weight: 600;
    line-height: 1.35;
  }}
  .takeaway.amber {{ background: #b45309; }}
</style>
</head>
<body>

<!-- ====================================================================== -->
<!-- SLIDE 1: CAPA                                                          -->
<!-- ====================================================================== -->
<section class="slide cover">
  <div>
    <span class="cover-tag">Laboratório de Inteligência Artificial I • CEFET-MG Campus Varginha</span>
    <h1 class="cover-title">Redes Neurais de Funções de Base Radial (RBF)</h1>
    <p class="cover-sub">Fundamentos Teóricos, Treinamento Híbrido em Dois Estágios e Aplicação Prática na Estimativa de Risco de Queimadas na Amazônia (2025–2026)</p>
  </div>

  <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap: 0.5cm; margin-top: 0.4cm;">
    <div style="background:rgba(255,255,255,0.10); border:1px solid rgba(255,255,255,0.20); border-radius:10px; padding:0.35cm 0.45cm;">
      <div style="font-size:9.5pt; color:#5eead4; font-weight:700; text-transform:uppercase;">Método Exclusivo</div>
      <div style="font-size:12pt; font-weight:700; margin-top:3px;">Rede RBF implementada do zero</div>
      <div style="font-size:9.6pt; color:#cbd5e1; margin-top:2px;">K-Means++ • Gaussianas • Mínimos Quadrados</div>
    </div>
    <div style="background:rgba(255,255,255,0.10); border:1px solid rgba(255,255,255,0.20); border-radius:10px; padding:0.35cm 0.45cm;">
      <div style="font-size:9.5pt; color:#5eead4; font-weight:700; text-transform:uppercase;">Dados Públicos Reais</div>
      <div style="font-size:12pt; font-weight:700; margin-top:3px;">13.675 estação-dias (INMET + INPE)</div>
      <div style="font-size:9.6pt; color:#cbd5e1; margin-top:2px;">Treino 2025 → Teste fora da amostra 2026</div>
    </div>
    <div style="background:rgba(255,255,255,0.10); border:1px solid rgba(255,255,255,0.20); border-radius:10px; padding:0.35cm 0.45cm;">
      <div style="font-size:9.5pt; color:#5eead4; font-weight:700; text-transform:uppercase;">Resultado Chave (2026)</div>
      <div style="font-size:12pt; font-weight:700; margin-top:3px;">AUC 0,881 • F1 0,702 • 96,8% em Out/26</div>
      <div style="font-size:9.6pt; color:#cbd5e1; margin-top:2px;">Supera baseline físico do INPE sem recalibração</div>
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

<!-- ====================================================================== -->
<!-- SLIDE 2: ROTEIRO E MOTIVACAO                                           -->
<!-- ====================================================================== -->
<section class="slide">
  <div class="header">
    <div class="header-left">
      <span class="kicker">Visão Geral</span>
      <div class="h-title">Roteiro da Apresentação e Motivação</div>
    </div>
    <span class="badge">~15 minutos</span>
  </div>
  <div class="body">
    <div class="grid-4">
      <div class="card accent">
        <h3>1. Fundamentos</h3>
        <p>O que é uma Rede RBF, arquitetura em 3 camadas, resposta local Gaussiana e por que ela resolve fronteiras não lineares.</p>
      </div>
      <div class="card accent">
        <h3>2. Treinamento</h3>
        <p>Aprendizado híbrido em 2 estágios: K-Means++ + largura &sigma; de Haykin + Mínimos Quadrados Regularizados (forma fechada).</p>
      </div>
      <div class="card accent">
        <h3>3. Estudo de Caso</h3>
        <p>Previsão diária de queimadas na Amazônia (2025 → 2026), protótipos aprendidos, métricas e crise de outubro/2026.</p>
      </div>
      <div class="card accent">
        <h3>4. Análise Crítica</h3>
        <p>Sensibilidade a <i>K</i> e &sigma; (underfitting vs. overfitting), comparação direta <b>RBF vs. MLP</b> e conclusões.</p>
      </div>
    </div>

    <div class="grid-2" style="margin-top:0.2cm;">
      <div class="card blue">
        <h3>Por que escolher Redes RBF?</h3>
        <ul>
          <li><b>Aproximação universal:</b> qualquer função contínua pode ser aproximada pela soma ponderada de funções radiais suaves.</li>
          <li><b>Treinamento rápido e determinístico:</b> a camada de saída tem solução matemática exata, sem ficar centenas de épocas no gradiente descendente.</li>
          <li><b>Transparência geométrica:</b> cada neurônio oculto representa um <i>protótipo real</i> no espaço dos dados (fácil de inspecionar!).</li>
        </ul>
      </div>
      <div class="card amber">
        <h3>O Desafio Real Abordado</h3>
        <ul>
          <li><b>Problema:</b> prever diariamente se haverá focos de calor em um raio de 25 km ao redor de estações meteorológicas da Amazônia.</li>
          <li><b>Rigor metodológico:</b> todos os parâmetros da RBF (médias, centros, &sigma;, pesos e corte) são aprendidos apenas em <b>2025</b> e congelados para teste cego em <b>2026</b>.</li>
          <li><b>Implementação própria:</b> construída do zero em Python, sem "caixa-preta".</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I (CEFET-MG)</span>
    <span>Slide <strong>2</strong> / 14</span>
  </div>
</section>

<!-- ====================================================================== -->
<!-- SLIDE 3: O QUE E UMA REDE RBF + ARQUITETURA                            -->
<!-- ====================================================================== -->
<section class="slide">
  <div class="header">
    <div class="header-left">
      <span class="kicker">Fundamentos Teóricos</span>
      <div class="h-title">Arquitetura de uma Rede Neural RBF (3 Camadas)</div>
    </div>
    <span class="badge">Broomhead &amp; Lowe (1988)</span>
  </div>
  <div class="body">
    <div class="grid-2-wide" style="align-items:stretch;">
      <!-- Diagrama SVG limpo da arquitetura -->
      <div class="card" style="display:flex; flex-direction:column; justify-content:center; align-items:center;">
        <svg viewBox="0 0 600 285" width="100%" style="max-height:8.2cm;">
          <!-- Conexoes Entrada -> Oculta -->
          <g stroke="#94a3b8" stroke-width="1.3" opacity="0.7">
            <line x1="95" y1="65" x2="270" y2="45"/><line x1="95" y1="65" x2="270" y2="110"/><line x1="95" y1="65" x2="270" y2="175"/><line x1="95" y1="65" x2="270" y2="240"/>
            <line x1="95" y1="142" x2="270" y2="45"/><line x1="95" y1="142" x2="270" y2="110"/><line x1="95" y1="142" x2="270" y2="175"/><line x1="95" y1="142" x2="270" y2="240"/>
            <line x1="95" y1="220" x2="270" y2="45"/><line x1="95" y1="220" x2="270" y2="110"/><line x1="95" y1="220" x2="270" y2="175"/><line x1="95" y1="220" x2="270" y2="240"/>
          </g>
          <!-- Conexoes Oculta -> Saida (com pesos w_j) -->
          <g stroke="#0f766e" stroke-width="2.1">
            <line x1="330" y1="45" x2="485" y2="142"/>
            <line x1="330" y1="110" x2="485" y2="142"/>
            <line x1="330" y1="175" x2="485" y2="142"/>
            <line x1="330" y1="240" x2="485" y2="142"/>
          </g>
          <!-- Labels camadas -->
          <text x="75" y="20" text-anchor="middle" font-size="12" font-weight="bold" fill="#334155">Entrada (d vars)</text>
          <text x="300" y="20" text-anchor="middle" font-size="12" font-weight="bold" fill="#0f766e">Oculta: K Gaussianas</text>
          <text x="515" y="20" text-anchor="middle" font-size="12" font-weight="bold" fill="#0369a1">Saída Linear</text>

          <!-- Nos Entrada -->
          <circle cx="75" cy="65" r="21" fill="#e2e8f0" stroke="#334155" stroke-width="2"/>
          <text x="75" y="70" text-anchor="middle" font-size="12" font-weight="bold" fill="#0f172a">x₁</text>
          <circle cx="75" cy="142" r="21" fill="#e2e8f0" stroke="#334155" stroke-width="2"/>
          <text x="75" y="147" text-anchor="middle" font-size="12" font-weight="bold" fill="#0f172a">x₂</text>
          <text x="75" y="185" text-anchor="middle" font-size="16" font-weight="bold" fill="#64748b">⋮</text>
          <circle cx="75" cy="220" r="21" fill="#e2e8f0" stroke="#334155" stroke-width="2"/>
          <text x="75" y="225" text-anchor="middle" font-size="12" font-weight="bold" fill="#0f172a">x_d</text>

          <!-- Nos Oculta (Gaussianas) -->
          <g fill="#ccfbf1" stroke="#0f766e" stroke-width="2.2">
            <rect x="255" y="27" width="90" height="36" rx="18"/>
            <rect x="255" y="92" width="90" height="36" rx="18"/>
            <rect x="255" y="157" width="90" height="36" rx="18"/>
            <rect x="255" y="222" width="90" height="36" rx="18"/>
          </g>
          <text x="300" y="50" text-anchor="middle" font-size="12" font-weight="bold" fill="#0f172a">φ₁(x) • c₁</text>
          <text x="300" y="115" text-anchor="middle" font-size="12" font-weight="bold" fill="#0f172a">φ₂(x) • c₂</text>
          <text x="300" y="180" text-anchor="middle" font-size="12" font-weight="bold" fill="#0f172a">φ₃(x) • c₃</text>
          <text x="300" y="245" text-anchor="middle" font-size="12" font-weight="bold" fill="#0f172a">φ_K(x) • c_K</text>

          <!-- Labels pesos -->
          <text x="415" y="78" font-size="11" font-weight="bold" fill="#0f766e">w₁</text>
          <text x="422" y="118" font-size="11" font-weight="bold" fill="#0f766e">w₂</text>
          <text x="422" y="175" font-size="11" font-weight="bold" fill="#0f766e">w₃</text>
          <text x="415" y="218" font-size="11" font-weight="bold" fill="#0f766e">w_K</text>

          <!-- No Saida -->
          <circle cx="515" cy="142" r="30" fill="#e0f2fe" stroke="#0284c7" stroke-width="2.5"/>
          <text x="515" y="139" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#0f172a">Σ + b</text>
          <text x="515" y="155" text-anchor="middle" font-size="11" font-weight="bold" fill="#0369a1">ŷ(x)</text>

          <!-- Nota inferior -->
          <text x="180" y="276" text-anchor="middle" font-size="10.5" fill="#475569">Distância Euclidiana ||x − c_j|| (sem pesos)</text>
          <text x="435" y="276" text-anchor="middle" font-size="10.5" fill="#0f766e" font-weight="bold">Pesos lineares w_j</text>
        </svg>
      </div>

      <!-- Equacoes e intuicao -->
      <div style="display:flex; flex-direction:column; gap:0.35cm;">
        <div class="card accent">
          <h3>1. Ativação Radial (Gaussiana)</h3>
          <div class="eq-box">&phi;<sub>j</sub>(<b>x</b>) = exp( &minus; ||<b>x</b> &minus; <b>c</b><sub>j</sub>||<sup>2</sup> / (2&sigma;<sub>j</sub><sup>2</sup>) )</div>
          <p>Mede a <b>similaridade</b> entre o dado <b>x</b> e o protótipo <b>c</b><sub>j</sub>. Vale <b>1</b> no centro exato e cai suavemente até <b>0</b> conforme <b>x</b> se afasta.</p>
        </div>
        <div class="card blue">
          <h3>2. Combinação Linear na Saída</h3>
          <div class="eq-box">&ycirc;(<b>x</b>) = &Sigma;<sub>j=1..K</sub> w<sub>j</sub> &middot; &phi;<sub>j</sub>(<b>x</b>) + b</div>
          <p>Cada protótipo "vota" com peso <i>w<sub>j</sub></i> (positivo = aumenta risco; negativo = reduz risco). O resultado final é uma soma suave.</p>
        </div>
      </div>
    </div>

    <div class="takeaway">
      Intuição-chave: enquanto um neurônio linear corta o espaço com um plano infinito, cada neurônio RBF cria uma "campânula" (região local) ao redor de um protótipo típico dos dados.
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I (CEFET-MG)</span>
    <span>Slide <strong>3</strong> / 14</span>
  </div>
</section>

<!-- ====================================================================== -->
<!-- SLIDE 4: DEMO DIDATICA 1D e 2D (FIGURA 1)                              -->
<!-- ====================================================================== -->
<section class="slide">
  <div class="header">
    <div class="header-left">
      <span class="kicker">Intuição Visual • Teorema de Cover</span>
      <div class="h-title">Por que a Camada Radial Funciona? (Regressão 1D &amp; Classificação 2D)</div>
    </div>
    <span class="badge">Exemplo Didático</span>
  </div>
  <div class="body">
    <div class="fig-wrap tall">
      <img src="{f1}" alt="Conceito 1D e 2D da Rede RBF" />
    </div>
    <div class="grid-2">
      <div class="card accent" style="padding:0.28cm 0.42cm;">
        <p><b>(a) Aproximação de funções:</b> somando apenas 6 Gaussianas ponderadas (linhas tracejadas), a RBF reconstrói fielmente uma curva não linear ruidosa.</p>
      </div>
      <div class="card blue" style="padding:0.28cm 0.42cm;">
        <p><b>(b) Teorema de Cover (1965):</b> um classificador linear erra quase metade (<b>54%</b>), pois nenhuma reta separa círculos concêntricos. Projetando via Gaussianas, a RBF atinge <b>100%</b>!</p>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I (CEFET-MG)</span>
    <span>Slide <strong>4</strong> / 14</span>
  </div>
</section>

<!-- ====================================================================== -->
<!-- SLIDE 5: TREINAMENTO HIBRIDO EM 2 ESTAGIOS                             -->
<!-- ====================================================================== -->
<section class="slide">
  <div class="header">
    <div class="header-left">
      <span class="kicker">Algoritmo de Aprendizado</span>
      <div class="h-title">Treinamento Híbrido em Dois Estágios (Rápido e Sem Mínimos Locais)</div>
    </div>
    <span class="badge">Haykin (2009)</span>
  </div>
  <div class="body">
    <div class="grid-2" style="align-items:stretch;">
      <div class="card accent">
        <h3>Estágio 1 — Não Supervisionado (Camada Oculta)</h3>
        <ul>
          <li><b>Passo 1.1 — Padronização (Z-score):</b> coloca todas as variáveis na mesma escala (&mu; = 0, &sigma; = 1) usando <i>somente</i> o conjunto de treino (evita vazamento de dados).</li>
          <li><b>Passo 1.2 — Centros via K-Means++:</b> agrupa os dados de entrada <b>X</b> em <i>K</i> clusters; os centroides viram os protótipos <b>c</b><sub>1</sub>, &hellip;, <b>c</b><sub>K</sub>.</li>
          <li><b>Passo 1.3 — Largura &sigma; (Fórmula de Haykin):</b> controla a sobreposição suave entre as Gaussianas:</li>
        </ul>
        <div class="eq-box">&sigma; = d<sub>max</sub> / &radic;(2K) &nbsp;&nbsp;(ajustada por fator de escala na CV)</div>
        <p style="font-size:9.6pt; color:#475569;">Onde <i>d</i><sub>max</sub> é a maior distância Euclidiana entre dois centros escolhidos.</p>
      </div>

      <div class="card blue">
        <h3>Estágio 2 — Supervisionado (Camada de Saída)</h3>
        <ul>
          <li><b>Passo 2.1 — Matriz de Ativações &Phi; (N &times; K+1):</b> calcula &phi;<sub>j</sub>(<b>x</b><sub>i</sub>) para cada dia <i>i</i> e cada centro <i>j</i>, mais uma coluna de 1s (bias <i>b</i>).</li>
          <li><b>Passo 2.2 — Mínimos Quadrados Regularizados (Ridge):</b> encontra o vetor ótimo de pesos <b>w</b> em <b>uma única solução fechada</b>:</li>
        </ul>
        <div class="eq-box"><b>w</b> = (&Phi;<sup>T</sup>&Phi; + &lambda;<b>I</b>)<sup>&minus;1</sup> &Phi;<sup>T</sup><b>y</b></div>
        <ul>
          <li><b>Por que &lambda;<b>I</b>?</b> Evita instabilidade numérica se dois centros ficarem próximos e reduz <i>overfitting</i>.</li>
          <li><b>Resultado prático:</b> treina 7.070 amostras em <b>&lt; 0,3 segundo</b> com ótimo global garantido na saída!</li>
        </ul>
      </div>
    </div>

    <div class="takeaway">
      Diferencial didático: não existe Backpropagation na saída! A otimização dos pesos w é um problema convexo linear com solução matemática exata.
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I (CEFET-MG)</span>
    <span>Slide <strong>5</strong> / 14</span>
  </div>
</section>

<!-- ====================================================================== -->
<!-- SLIDE 6: ESTUDO DE CASO REAL — AMAZONIA 2025 -> 2026                   -->
<!-- ====================================================================== -->
<section class="slide">
  <div class="header">
    <div class="header-left">
      <span class="kicker">Aplicação em Dados Públicos Reais</span>
      <div class="h-title">Estudo de Caso: Risco Diário de Queimadas na Amazônia (2025 → 2026)</div>
    </div>
    <span class="badge">INMET + BDQueimadas/INPE</span>
  </div>
  <div class="body">
    <div class="kpi-row">
      <div class="kpi">
        <div class="kpi-val">7.070</div>
        <div class="kpi-lbl">Dias de Treino/CV (2025 • 20 estações)</div>
      </div>
      <div class="kpi blue">
        <div class="kpi-val">6.605</div>
        <div class="kpi-lbl">Dias Teste Cego (Jan–Out/2026 • 22 est.)</div>
      </div>
      <div class="kpi amber">
        <div class="kpi-val">25 km</div>
        <div class="kpi-lbl">Raio geodésico (Haversine Estação × Foco)</div>
      </div>
      <div class="kpi red">
        <div class="kpi-val">27%</div>
        <div class="kpi-lbl">Prevalência de dias c/ fogo (26,8% / 27,4%)</div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card accent">
        <h3>As 9 Variáveis de Entrada (0 valores nulos!)</h3>
        <ul>
          <li><b>Térmicas:</b> Temperatura máxima (<i>T</i><sub>max</sub>) e média (<i>T</i><sub>méd</sub>).</li>
          <li><b>Higrométricas:</b> Umidade relativa mínima (<i>UR</i><sub>min</sub>) e média (<i>UR</i><sub>méd</sub>).</li>
          <li><b>Secura &amp; Chuva:</b> Precipitação diária transformada por <code>log(1+P)</code>, Dias Sem Chuva (<i>DSC</i>) e Período de Secura Equivalente (<i>PSE</i>).</li>
          <li><b>Sazonalidade Cíclica:</b> <code>sen(2&pi;&middot;mês/12)</code> e <code>cos(2&pi;&middot;mês/12)</code> — garante que Dezembro fique geometricamente vizinho de Janeiro!</li>
        </ul>
      </div>

      <div class="card blue">
        <h3>Protocolo Experimental Rigoroso (Zero Vazamento)</h3>
        <ul>
          <li><b>Seleção de hiperparâmetros (<i>K</i> e &sigma;):</b> feita 100% via <b>Validação Cruzada 5-Fold em 2025</b> (sem jamais olhar 2026).</li>
          <li><b>Teste Fora da Amostra (Out-of-Time):</b> rede treinada em 2025 é congelada e aplicada diretamente em <b>Jan–Out/2026</b> (incluindo novas estações como Parintins/AM e Cacoal/RO).</li>
          <li><b>Modelos comparados:</b> (1) Equação Física Oficial do INPE; (2) Modelo Linear (Regressão Logística); (3) RBF com 3 vars; (4) RBF com 9 vars.</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I (CEFET-MG)</span>
    <span>Slide <strong>6</strong> / 14</span>
  </div>
</section>

<!-- ====================================================================== -->
<!-- SLIDE 7: PROTOTIPOS CLIMATICOS APRENDIDOS (FIGURA 4)                   -->
<!-- ====================================================================== -->
<section class="slide">
  <div class="header">
    <div class="header-left">
      <span class="kicker">Interpretabilidade Geométrica da RBF</span>
      <div class="h-title">O que a Rede Aprendeu? Mapa dos Protótipos Climáticos e Pesos w<sub>j</sub></div>
    </div>
    <span class="badge">K-Means + Pesos de Saída</span>
  </div>
  <div class="body">
    <div class="fig-wrap tall">
      <img src="{f4}" alt="Mapa dos Protótipos Climáticos" />
    </div>
    <div class="takeaway">
      Sem nenhuma regra programada à mão, o K-Means posicionou centros em toda a nuvem climática e os Mínimos Quadrados atribuíram pesos vermelhos (positivos) aos regimes secos e pesos azuis (negativos) aos dias úmidos!
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I (CEFET-MG)</span>
    <span>Slide <strong>7</strong> / 14</span>
  </div>
</section>

<!-- ====================================================================== -->
<!-- SLIDE 8: CURVAS ROC COMPARATIVAS (FIGURA 2) + TABELA                   -->
<!-- ====================================================================== -->
<section class="slide">
  <div class="header">
    <div class="header-left">
      <span class="kicker">Resultados Quantitativos</span>
      <div class="h-title">Desempenho Comparativo: Curvas ROC em 2025 e 2026 (Fora da Amostra)</div>
    </div>
    <span class="badge">K = {hp['K']} • &sigma; = {fmt(hp['sigma_value'], 2)}</span>
  </div>
  <div class="body">
    <div class="fig-wrap med">
      <img src="{f2}" alt="Curvas ROC Comparativas" />
    </div>
    <table>
      <thead>
        <tr>
          <th>Modelo Avaliado</th>
          <th class="num">AUC 2025 (CV-5)</th>
          <th class="num">F1 2025 (CV-5)</th>
          <th class="num">AUC 2026 (OOT)</th>
          <th class="num">F1 2026 (Corte Congel.)</th>
          <th class="num">Sensibilidade 2026</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>INPE Físico Determinístico (corte op. 0,40)</td>
          <td class="num">{fmt(r25['inpe_det']['auc_roc'])}</td>
          <td class="num">0,549*</td>
          <td class="num">{fmt(r26['inpe_det']['auc_roc'])}</td>
          <td class="num">{fmt(r26['inpe_det_op040']['f1'])}</td>
          <td class="num">{fmt_pct(r26['inpe_det_op040']['recall'])}</td>
        </tr>
        <tr>
          <td>Modelo Linear (Regressão Logística • 9 vars)</td>
          <td class="num">{fmt(r25['linear_9vars']['auc_roc'])}</td>
          <td class="num">{fmt(r25['linear_9vars']['f1'])}</td>
          <td class="num"><b>{fmt(r26['linear_9vars']['auc_roc'])}</b></td>
          <td class="num">{fmt(r26['linear_9vars']['f1'])}</td>
          <td class="num">{fmt_pct(r26['linear_9vars']['recall'])}</td>
        </tr>
        <tr>
          <td>Rede RBF — 3 variáveis (<i>T</i><sub>max</sub>, <i>UR</i><sub>min</sub>, <i>PSE</i>)</td>
          <td class="num">{fmt(r25['rbf_3vars']['auc_roc'])}</td>
          <td class="num">{fmt(r25['rbf_3vars']['f1'])}</td>
          <td class="num">{fmt(r26['rbf_3vars']['auc_roc'])}</td>
          <td class="num">{fmt(r26['rbf_3vars']['f1'])}</td>
          <td class="num">{fmt_pct(r26['rbf_3vars']['recall'])}</td>
        </tr>
        <tr class="hl">
          <td>Rede RBF — 9 variáveis (K = {hp['K']}, &lambda; = 1,0)</td>
          <td class="num">{fmt(r25['rbf_9vars']['auc_roc'])}</td>
          <td class="num">{fmt(r25['rbf_9vars']['f1'])}</td>
          <td class="num">{fmt(r26['rbf_9vars']['auc_roc'])}</td>
          <td class="num">{fmt(r26['rbf_9vars']['f1'])}</td>
          <td class="num">{fmt_pct(r26['rbf_9vars']['recall'])}</td>
        </tr>
      </tbody>
    </table>
  </div>
  <div class="footer">
    <span>*No corte otimizado de 2025 (0,085), o INPE obtém F1 = 0,630 (2025) e 0,668 (2026) — ainda abaixo da RBF 9 vars (0,702).</span>
    <span>Slide <strong>8</strong> / 14</span>
  </div>
</section>

<!-- ====================================================================== -->
<!-- SLIDE 9: MATRIZ DE CONFUSAO E ANALISE CRITICA (FIGURA 6)               -->
<!-- ====================================================================== -->
<section class="slide">
  <div class="header">
    <div class="header-left">
      <span class="kicker">Generalização Fora da Amostra (Jan–Out/2026)</span>
      <div class="h-title">Matriz de Confusão e Análise Honesta dos Resultados</div>
    </div>
    <span class="badge">N = 6.605 dias inéditos</span>
  </div>
  <div class="body">
    <div class="fig-wrap med">
      <img src="{f6}" alt="Matriz de Confusão e Comparativo 2026" />
    </div>
    <div class="grid-3">
      <div class="card accent" style="padding:0.3cm 0.4cm;">
        <h3>Ganho real de +9 variáveis</h3>
        <p>Passar de 3 para 9 variáveis elevou a AUC-2026 de <b>0,867</b> para <b>0,881</b> e o F1 para <b>0,702</b> — sem perder estabilidade.</p>
      </div>
      <div class="card blue" style="padding:0.3cm 0.4cm;">
        <h3>RBF vs. INPE (+10,8 p.p. em F1)</h3>
        <p>No teste de 2026, a RBF acertou <b>1.417</b> de 1.808 dias com fogo (<b>78,4%</b> de sensibilidade vs. <b>53,6%</b> do INPE em 0,40).</p>
      </div>
      <div class="card amber" style="padding:0.3cm 0.4cm;">
        <h3>Leitura honesta: RBF vs. Linear</h3>
        <p>Em 2026 a AUC é estatisticamente empatada (0,881 vs. 0,885), mas a RBF entrega <b>maior F1 (0,702 vs. 0,683)</b> e <b>+8,5 p.p. em sensibilidade</b>!</p>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I (CEFET-MG)</span>
    <span>Slide <strong>9</strong> / 14</span>
  </div>
</section>

<!-- ====================================================================== -->
<!-- SLIDE 10: CRISE DE OUTUBRO DE 2026 (FIGURA 5)                          -->
<!-- ====================================================================== -->
<section class="slide">
  <div class="header">
    <div class="header-left">
      <span class="kicker">Validação em Cenário Extremo (Outubro/2026)</span>
      <div class="h-title">Crise de Outubro/2026: Parintins (AM) e Pacajá (PA)</div>
    </div>
    <span class="badge">Sensibilidade RBF: 96,8%</span>
  </div>
  <div class="body">
    <div class="fig-wrap tall">
      <img src="{f5}" alt="Estudo de Caso Outubro 2026" />
    </div>
    <div class="grid-2">
      <div class="card accent" style="padding:0.28cm 0.42cm;">
        <p><b>Resiliência a chuvas isoladas:</b> nos dias 26/10 (Parintins) e 19/10 (Pacajá), o índice do INPE colapsa perto de <b>0,01–0,08</b>; a RBF apenas modula o risco e mantém o alerta ativo!</p>
      </div>
      <div class="card blue" style="padding:0.28cm 0.42cm;">
        <p><b>Balanço em Outubro/2026 (433 dias com fogo):</b> a Rede RBF alertou <b>419 dias (96,8%)</b> — contra 296 dias (<b>68,4%</b>) do INPE no corte 0,40 e 404 (<b>93,3%</b>) do modelo Linear.</p>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I (CEFET-MG)</span>
    <span>Slide <strong>10</strong> / 14</span>
  </div>
</section>

<!-- ====================================================================== -->
<!-- SLIDE 11: SENSIBILIDADE DE K E SIGMA (FIGURA 3 — ANTI-PERGUNTAS!)      -->
<!-- ====================================================================== -->
<section class="slide">
  <div class="header">
    <div class="header-left">
      <span class="kicker">Ajuste de Hiperparâmetros • Blindagem Científica</span>
      <div class="h-title">Como Escolher K (Centros) e &sigma; (Largura)? Underfitting vs. Overfitting</div>
    </div>
    <span class="badge">Análise de Sensibilidade</span>
  </div>
  <div class="body">
    <div class="fig-wrap tall">
      <img src="{f3}" alt="Sensibilidade de K e Sigma" />
    </div>
    <div class="grid-2">
      <div class="card accent" style="padding:0.28cm 0.42cm;">
        <p><b>(a) Efeito de <i>K</i>:</b> com <i>K</i> = 3 há <i>underfitting</i> (poucos protótipos). Acima de <i>K</i> = 60 o treino sobe até 0,885 mas o teste de 2026 <b>cai para 0,848</b> (<i>overfitting</i> clássico!). O pico na CV-5 é em <b><i>K</i> = 40</b>.</p>
      </div>
      <div class="card amber" style="padding:0.28cm 0.42cm;">
        <p><b>(b) Efeito de &sigma;:</b> com &sigma; muito estreito (0,25&times;), cada Gaussiana vira um "alfinete" isolado e o desempenho despenca (0,81). Entre <b>1,0&times; e 2,0&times;</b> de Haykin, a interpolação é suave e estável.</p>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I (CEFET-MG)</span>
    <span>Slide <strong>11</strong> / 14</span>
  </div>
</section>

<!-- ====================================================================== -->
<!-- SLIDE 12: RBF vs MLP                                                   -->
<!-- ====================================================================== -->
<section class="slide">
  <div class="header">
    <div class="header-left">
      <span class="kicker">Posicionamento em Inteligência Artificial</span>
      <div class="h-title">Rede RBF vs. MLP (Perceptron Multicamadas): Quando Usar Cada Uma?</div>
    </div>
    <span class="badge">Comparativo Teórico</span>
  </div>
  <div class="body">
    <table>
      <thead>
        <tr>
          <th style="width:22%;">Aspecto</th>
          <th style="width:39%;">Rede RBF (Radial Basis Function)</th>
          <th style="width:39%;">Rede MLP (Multilayer Perceptron)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><b>Tipo de resposta</b></td>
          <td><b>Local</b> — cada neurônio só ativa perto do seu centro <b>c</b><sub>j</sub> (hiperesferas / Gaussianas).</td>
          <td><b>Global</b> — cada neurônio divide todo o espaço com hiperplanos (sigmoide / ReLU).</td>
        </tr>
        <tr>
          <td><b>Treinamento</b></td>
          <td><b>Híbrido em 2 estágios</b> (K-Means + Mínimos Quadrados). Rápido e sem mínimos locais na saída.</td>
          <td><b>Iterativo (Backpropagation)</b> — exige centenas de épocas, taxa de aprendizado e pode cair em mínimos locais.</td>
        </tr>
        <tr>
          <td><b>Interpretabilidade</b></td>
          <td><b>Alta</b> — centros <b>c</b><sub>j</sub> são protótipos reais inspecionáveis (ex.: perfis climáticos).</td>
          <td><b>Baixa ("caixa-preta")</b> — pesos distribuídos por várias camadas ocultas.</td>
        </tr>
        <tr>
          <td><b>Escalabilidade</b></td>
          <td>Sofre com a <b>maldição da dimensionalidade</b> (distância Euclidiana perde poder com centenas/milhares de atributos).</td>
          <td><b>Excelente</b> em altíssimas dimensões (imagens, áudio, texto — base do Deep Learning).</td>
        </tr>
        <tr class="hl">
          <td><b>Quando escolher?</b></td>
          <td>Bases tabulares/físicas de baixa a média dimensão, aproximação suave de funções e necessidade de treino ultrarrápido.</td>
          <td>Problemas de alta dimensão, grandes volumes de dados e necessidade de múltiplas camadas de abstração.</td>
        </tr>
      </tbody>
    </table>

    <div class="takeaway" style="margin-top:0.15cm;">
      Resumo para decisão de engenharia: nenhuma rede é universalmente melhor — a RBF brilha em problemas físicos/tabulares com até algumas dezenas de variáveis contínuas, exatamente como o nosso caso!
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I (CEFET-MG)</span>
    <span>Slide <strong>12</strong> / 14</span>
  </div>
</section>

<!-- ====================================================================== -->
<!-- SLIDE 13: CONCLUSOES E LIMITACOES                                      -->
<!-- ====================================================================== -->
<section class="slide">
  <div class="header">
    <div class="header-left">
      <span class="kicker">Síntese Final</span>
      <div class="h-title">Conclusões, Limitações e Aprendizados</div>
    </div>
    <span class="badge">Fechamento</span>
  </div>
  <div class="body">
    <div class="grid-2" style="align-items:stretch;">
      <div class="card accent">
        <h3>Principais Conclusões</h3>
        <ul>
          <li><b>Implementação transparente:</b> a Rede RBF construída do zero (K-Means++ + Gaussianas + Ridge) treinou em fração de segundo e generalizou muito bem para um ano futuro mais severo.</li>
          <li><b>Desempenho sólido em 2026 (OOT):</b> atingiu <b>AUC = 0,881</b>, melhor <b>F1 = 0,702</b> e <b>96,8% de sensibilidade</b> na crise de outubro/2026, superando o modelo operacional do INPE.</li>
          <li><b>Qualidade didática:</b> os gráficos de <i>K</i>, &sigma; e protótipos <b>c</b><sub>j</sub> tornam visíveis conceitos clássicos de IA (bias-variância, regularização e projeção não linear).</li>
        </ul>
      </div>

      <div class="card amber">
        <h3>Limitações Honestas &amp; Trabalhos Futuros</h3>
        <ul>
          <li><b>Foco meteorológico:</b> o modelo usa apenas clima/sazonalidade; não inclui ignição antrópica nem cobertura do solo (o que explica parte dos falsos positivos em dias secos sem fogo).</li>
          <li><b>Sensibilidade à escala e dimensão:</b> exigir normalização rigorosa e escolher bem <i>K</i>/&sigma; é indispensável — caso contrário, <i>K</i> excessivo gera <i>overfitting</i> rápido.</li>
          <li><b>Próximos passos:</b> testar inicialização supervisionada de centros, distância de Mahalanobis (elipses orientadas) e inclusão de dados de uso do solo.</li>
        </ul>
      </div>
    </div>

    <div class="card dark" style="padding:0.32cm 0.5cm;">
      <h3>Reprodutibilidade &amp; Código</h3>
      <p style="color:#e2e8f0;">Todo o experimento foi implementado em Python puro/NumPy (<b>sem caixa-preta</b>) com os dados públicos oficiais do INMET e INPE (2025 e Jan–Out/2026), garantindo 100% de reprodutibilidade dos gráficos e métricas apresentados.</p>
    </div>
  </div>
  <div class="footer">
    <span>Redes Neurais RBF • Laboratório de Inteligência Artificial I (CEFET-MG)</span>
    <span>Slide <strong>13</strong> / 14</span>
  </div>
</section>

<!-- ====================================================================== -->
<!-- SLIDE 14: OBRIGADO + REFERENCIAS                                       -->
<!-- ====================================================================== -->
<section class="slide cover">
  <div>
    <span class="cover-tag">Encerramento • Aberto para Perguntas</span>
    <h1 class="cover-title" style="font-size:34pt; margin-top:26px;">Obrigado pela atenção!</h1>
    <p class="cover-sub">Dúvidas, comentários ou curiosidades sobre a arquitetura RBF, escolha de hiperparâmetros ou experimentos?</p>
  </div>

  <div style="background:rgba(255,255,255,0.10); border:1px solid rgba(255,255,255,0.22); border-radius:10px; padding:0.45cm 0.6cm; font-size:9.6pt; line-height:1.5; color:#e2e8f0;">
    <div style="font-weight:700; color:#5eead4; margin-bottom:5px; text-transform:uppercase; font-size:9.2pt;">Referências Principais</div>
    • Broomhead, D. S. &amp; Lowe, D. (1988). <i>Multivariable functional interpolation and adaptive networks.</i> Complex Systems, 2, 321–355.<br/>
    • Cover, T. M. (1965). <i>Geometrical and statistical properties of systems of linear inequalities with applications in pattern recognition.</i> IEEE Trans. Electronic Computers.<br/>
    • Haykin, S. (2009). <i>Neural Networks and Learning Machines</i> (3rd ed.). Pearson Education (Capítulo 5 — Radial-Basis Function Networks).<br/>
    • Setzer, A. W., Sismanoglu, R. A. &amp; Martins, G. (2017). <i>Metodologia do Cálculo do Risco de Fogo do Programa Queimadas do INPE — Versão 10.</i><br/>
    • Bases públicas oficiais: INMET (Dados Históricos 2025/2026) e INPE/BDQueimadas (Focos de Calor 2025 e Mensais Jan–Out/2026).
  </div>

  <div class="cover-footer">
    <div><strong>Caio Magalhães Fonseca Arantes</strong> • caiomfonsecaarantes07@gmail.com</div>
    <div>Laboratório de Inteligência Artificial I • CEFET-MG Campus Varginha</div>
  </div>
</section>

<!-- ====================================================================== -->
<!-- BACKUP B1: NORMALIZACAO + REGULARIZACAO RIDGE                          -->
<!-- ====================================================================== -->
<section class="slide">
  <div class="header backup">
    <div class="header-left">
      <span class="kicker">Slide de Backup B1 • Arguição</span>
      <div class="h-title">Por que Normalizar (Z-Score) e Regularizar (&lambda;I) na RBF?</div>
    </div>
    <span class="badge">Backup B1</span>
  </div>
  <div class="body">
    <div class="grid-2" style="align-items:stretch;">
      <div class="card accent">
        <h3>1. Por que Normalizar antes da Distância Euclidiana?</h3>
        <p>Na Gaussiana &phi;<sub>j</sub>(<b>x</b>) = exp(&minus;||<b>x</b> &minus; <b>c</b><sub>j</sub>||<sup>2</sup> / 2&sigma;<sup>2</sup>), todas as variáveis entram somadas ao quadrado:</p>
        <ul>
          <li>Sem normalizar: <b>PSE</b> varia de 0 a 105 (&Delta;<sup>2</sup> até 11.025) e <b>UR</b> de 15 a 100 (&Delta;<sup>2</sup> até 7.225), enquanto <b>sen(mês)</b> varia de &minus;1 a +1 (&Delta;<sup>2</sup> &le; 4).</li>
          <li>Resultado sem Z-score: a rede praticamente <b>ignora</b> temperatura, chuva e sazonalidade!</li>
          <li>Regra de ouro: &mu; e &sigma; são calculados <b>exclusivamente em 2025</b> e aplicados em 2026 para evitar <i>data leakage</i>.</li>
        </ul>
      </div>

      <div class="card amber">
        <h3>2. Por que Regularização Ridge (&lambda;I) na Saída?</h3>
        <div class="eq-box"><b>w</b> = (&Phi;<sup>T</sup>&Phi; + &lambda;<b>I</b>)<sup>&minus;1</sup> &Phi;<sup>T</sup><b>y</b></div>
        <ul>
          <li><b>Problema numérico:</b> quando <i>K</i> é alto ou dois centros ficam próximos, colunas de &Phi; ficam quase colineares → matriz &Phi;<sup>T</sup>&Phi; quase singular (inversa explode!).</li>
          <li><b>Efeito do &lambda; = 1,0:</b> soma &lambda; na diagonal (exceto no bias), tornando o sistema sempre bem-condicionado e impedindo pesos gigantes (+1000 / &minus;1000) que causam oscilações bruscas.</li>
          <li><b>Bônus:</b> reduz variância e melhora a generalização fora da amostra em 2026!</li>
        </ul>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Slide de Backup (Arguição) • Redes Neurais RBF</span>
    <span>Backup <strong>B1</strong></span>
  </div>
</section>

<!-- ====================================================================== -->
<!-- BACKUP B2: SIGMA GLOBAL vs LOCAL + DETALHES OUTUBRO 2026               -->
<!-- ====================================================================== -->
<section class="slide">
  <div class="header backup">
    <div class="header-left">
      <span class="kicker">Slide de Backup B2 • Arguição</span>
      <div class="h-title">Comparação &sigma; Global vs. &sigma; Local e Detalhamento da Crise Out/2026</div>
    </div>
    <span class="badge">Backup B2</span>
  </div>
  <div class="body">
    <div class="grid-2">
      <div class="card accent">
        <h3>Largura &sigma;: Global (Haykin) vs. Local por Cluster</h3>
        <ul>
          <li><b>&sigma; Global (Haykin):</b> um único raio &sigma; = d<sub>max</sub>/&radic;(2K) ajustado por CV (2,98) → <b>AUC 2026 = {fmt(r26['rbf_9vars']['auc_roc'], 4)}</b>.</li>
          <li><b>&sigma; Local (por cluster):</b> cada centro usa a distância média dos pontos do seu próprio grupo → <b>AUC 2026 = {fmt(hp['local_sigma_oot2026_auc'], 4)}</b>.</li>
          <li><b>Conclusão:</b> desempenho praticamente idêntico (&Delta; = 0,0014), mas a formulação global tem apenas <b>1 hiperparâmetro</b> a calibrar e evita clusters isolados com &sigma; minúsculo.</li>
        </ul>
      </div>

      <div class="card blue">
        <h3>Crise de Outubro/2026 (N = {roct['n_days']} dias; {roct['n_pos']} com fogo)</h3>
        <table>
          <thead>
            <tr><th>Modelo</th><th class="num">TP</th><th class="num">FN</th><th class="num">Sensib.</th><th class="num">F1</th></tr>
          </thead>
          <tbody>
            <tr>
              <td>INPE (corte 0,40)</td>
              <td class="num">{roct['inpe_det_op040']['cm']['TP']}</td>
              <td class="num">{roct['inpe_det_op040']['cm']['FN']}</td>
              <td class="num">{fmt_pct(roct['inpe_det_op040']['recall'])}</td>
              <td class="num">{fmt(roct['inpe_det_op040']['f1'])}</td>
            </tr>
            <tr>
              <td>Linear (9 vars)</td>
              <td class="num">{roct['linear_9vars']['cm']['TP']}</td>
              <td class="num">{roct['linear_9vars']['cm']['FN']}</td>
              <td class="num">{fmt_pct(roct['linear_9vars']['recall'])}</td>
              <td class="num">{fmt(roct['linear_9vars']['f1'])}</td>
            </tr>
            <tr class="hl">
              <td>RBF (9 vars)</td>
              <td class="num">{roct['rbf_9vars']['cm']['TP']}</td>
              <td class="num">{roct['rbf_9vars']['cm']['FN']}</td>
              <td class="num">{fmt_pct(roct['rbf_9vars']['recall'])}</td>
              <td class="num">{fmt(roct['rbf_9vars']['f1'])}</td>
            </tr>
          </tbody>
        </table>
        <p style="font-size:9.3pt; color:#475569; margin-top:6px;">Na crise extrema, a RBF reduziu falsos negativos de <b>137</b> (INPE) para apenas <b>14</b> dias perdidos!</p>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Slide de Backup (Arguição) • Redes Neurais RBF</span>
    <span>Backup <strong>B2</strong></span>
  </div>
</section>

<!-- ====================================================================== -->
<!-- BACKUP B3: IMPLEMENTACAO DO ZERO (CODIGO)                              -->
<!-- ====================================================================== -->
<section class="slide">
  <div class="header backup">
    <div class="header-left">
      <span class="kicker">Slide de Backup B3 • Arguição</span>
      <div class="h-title">Implementação da Rede RBF do Zero (Sem Caixa-Preta)</div>
    </div>
    <span class="badge">Backup B3</span>
  </div>
  <div class="body">
    <pre class="code"><span class="kw">class</span> <span class="fn">RBFNetwork</span>:
    <span class="kw">def</span> <span class="fn">_gaussian_phi</span>(self, Xs):
        <span class="cm"># Matriz de distancias ao quadrado ||x_i - c_j||^2 vetorizada</span>
        x_norm = np.sum(Xs ** <span class="num-c">2</span>, axis=<span class="num-c">1</span>, keepdims=<span class="kw">True</span>)
        c_norm = np.sum(self.centers_ ** <span class="num-c">2</span>, axis=<span class="num-c">1</span>)[<span class="kw">None</span>, :]
        sq_dists = np.maximum(x_norm + c_norm - <span class="num-c">2.0</span> * (Xs @ self.centers_.T), <span class="num-c">0.0</span>)
        Phi = np.exp(-sq_dists / (<span class="num-c">2.0</span> * (self.sigmas_[<span class="kw">None</span>, :] ** <span class="num-c">2</span>)))
        <span class="kw">return</span> np.hstack([Phi, np.ones((Xs.shape[<span class="num-c">0</span>], <span class="num-c">1</span>))])  <span class="cm"># + coluna de bias</span>

    <span class="kw">def</span> <span class="fn">fit</span>(self, X, y):
        Xs = self._standardize_fit(X)                         <span class="cm"># Z-score (somente treino)</span>
        self.centers_, labels = self._kmeans_pp(Xs)           <span class="cm"># Estagio 1: K-Means++</span>
        self.sigmas_ = self._compute_sigmas(Xs, self.centers_, labels)  <span class="cm"># Haykin</span>
        Phi = self._gaussian_phi(Xs)                          <span class="cm"># Ativacoes Gaussianas</span>
        I = np.eye(Phi.shape[<span class="num-c">1</span>]); I[-<span class="num-c">1</span>, -<span class="num-c">1</span>] = <span class="num-c">0.0</span>            <span class="cm"># Nao regulariza o bias</span>
        <span class="cm"># Estagio 2: Solucao fechada via Minimos Quadrados Regularizados (Ridge)</span>
        self.weights_ = np.linalg.solve(Phi.T @ Phi + self.reg_lambda * I, Phi.T @ y)
        <span class="kw">return</span> self

    <span class="kw">def</span> <span class="fn">predict_score</span>(self, X):
        <span class="kw">return</span> np.clip(self._gaussian_phi(self._standardize_transform(X)) @ self.weights_, <span class="num-c">0.0</span>, <span class="num-c">1.0</span>)</pre>

    <div class="takeaway amber">
      Também temos uma versão 100% Python puro (zero bibliotecas externas, rodando em ~2,3s no Linux Mint via <code>python3 rbf_emergencia_puro.py</code>) e um notebook pronto para Google Colab!
    </div>
  </div>
  <div class="footer">
    <span>Slide de Backup (Arguição) • Redes Neurais RBF</span>
    <span>Backup <strong>B3</strong></span>
  </div>
</section>

</body>
</html>
"""
    hp_file = SCRATCH / "apresentacao_rbf.html"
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
    print(f"PDF de slides gerado: {OUT_PDF} ({OUT_PDF.stat().st_size / (1024*1024):.2f} MB)")


def main():
    hp_file = build_html()
    render_pdf(hp_file)


if __name__ == "__main__":
    main()
