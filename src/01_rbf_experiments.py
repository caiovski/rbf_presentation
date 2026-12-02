"""
01_rbf_experiments.py
Implementacao completa de uma Rede Neural de Funcoes de Base Radial (RBF) DO ZERO
(K-Means + Ativacao Gaussiana + Minimos Quadrados Regularizados / Pseudoinversa)
aplicada a previsao diaria de risco de queimadas na Amazonia (2025 -> 2026 Out-of-Time).

Gera:
  - results/metricas_rbf.json
  - figures/fig1_rbf_conceito_2d_1d.png
  - figures/fig2_resultados_roc_comparativo.png
  - figures/fig3_sensibilidade_K_sigma.png
  - figures/fig4_prototipos_centros_rbf.png
  - figures/fig5_crise_outubro_2026_rbf.png
  - figures/fig6_matriz_confusao_e_calibracao.png
"""

import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix, roc_curve
)
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RES_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
RES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Estilo global limpo para slides widescreen
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 240,
})


# ==============================================================================
# 1. IMPLEMENTACAO DA REDE NEURAL RBF DO ZERO (NUMPY PURO)
# ==============================================================================
class RBFNetwork:
    """
    Rede Neural RBF (Radial Basis Function) implementada do zero em 2 estagios:
      Estagio 1 (Nao supervisionado):
        - Padronizacao Z-score das entradas (media e desvio do treino)
        - K-Means++ para descobrir os K centros c_j
        - Calculo do raio/largura sigma_j (Haykin global ou local por cluster)
      Estagio 2 (Supervisionado):
        - Matriz de ativacoes Gaussianas Phi (N x (K + 1), com termo de bias)
        - Solucao fechada via Minimos Quadrados Regularizados (Ridge):
            W = (Phi^T Phi + lambda * I)^(-1) Phi^T y
    """

    def __init__(self, n_centers=30, sigma_mode="haykin", sigma_scale=1.0,
                 reg_lambda=1e-2, seed=42, max_iter=35):
        self.n_centers = n_centers
        self.sigma_mode = sigma_mode  # 'haykin' ou 'local'
        self.sigma_scale = sigma_scale
        self.reg_lambda = reg_lambda
        self.seed = seed
        self.max_iter = max_iter

    def _standardize_fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        return (X - self.mean_) / self.std_

    def _standardize_transform(self, X):
        return (X - self.mean_) / self.std_

    def _kmeans_pp(self, Xs):
        rng = np.random.default_rng(self.seed)
        n, d = Xs.shape
        K = min(self.n_centers, n)
        centers = np.empty((K, d), dtype=float)
        # Primeiro centro aleatorio
        idx0 = rng.integers(0, n)
        centers[0] = Xs[idx0]
        # K-Means++ inicializacao
        closest_sq = np.sum((Xs - centers[0]) ** 2, axis=1)
        for c in range(1, K):
            probs = closest_sq / np.maximum(closest_sq.sum(), 1e-12)
            idx = rng.choice(n, p=probs)
            centers[c] = Xs[idx]
            new_sq = np.sum((Xs - centers[c]) ** 2, axis=1)
            closest_sq = np.minimum(closest_sq, new_sq)

        # Iteracoes de Lloyd (vetorizado via identidade ||x-c||^2 = ||x||^2 + ||c||^2 - 2 x.c)
        labels = np.zeros(n, dtype=int)
        x_norm = np.sum(Xs ** 2, axis=1, keepdims=True)
        for _ in range(self.max_iter):
            c_norm = np.sum(centers ** 2, axis=1)[None, :]
            dists = np.maximum(x_norm + c_norm - 2.0 * (Xs @ centers.T), 0.0)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for j in range(K):
                mask = labels == j
                if np.any(mask):
                    centers[j] = Xs[mask].mean(axis=0)
                else:
                    centers[j] = Xs[rng.integers(0, n)]
        return centers, labels

    def _compute_sigmas(self, Xs, centers, labels):
        K = centers.shape[0]
        if self.sigma_mode == "haykin":
            # Formula classica de Haykin (2009): sigma = d_max / sqrt(2 * K)
            c_norm = np.sum(centers ** 2, axis=1, keepdims=True)
            c_sq = np.maximum(c_norm + c_norm.T - 2.0 * (centers @ centers.T), 0.0)
            d_max = float(np.sqrt(np.max(c_sq))) if K > 1 else 1.0
            sigma_base = max(d_max / np.sqrt(2.0 * K), 0.15)
            sigmas = np.full(K, sigma_base * self.sigma_scale, dtype=float)
        else:
            # Sigma local: distancia media dos pontos do cluster ao seu centro
            sigmas = np.zeros(K, dtype=float)
            for j in range(K):
                mask = labels == j
                if np.sum(mask) > 1:
                    d = np.sqrt(np.sum((Xs[mask] - centers[j]) ** 2, axis=1))
                    sigmas[j] = max(float(np.mean(d)), 0.15)
                else:
                    sigmas[j] = 1.0
            sigmas *= self.sigma_scale
        return sigmas

    def _gaussian_phi(self, Xs):
        # Phi_ij = exp(-||x_i - c_j||^2 / (2 * sigma_j^2))
        x_norm = np.sum(Xs ** 2, axis=1, keepdims=True)
        c_norm = np.sum(self.centers_ ** 2, axis=1)[None, :]
        sq_dists = np.maximum(x_norm + c_norm - 2.0 * (Xs @ self.centers_.T), 0.0)
        Phi = np.exp(-sq_dists / (2.0 * (self.sigmas_[None, :] ** 2)))
        # Adiciona coluna de bias (1.0)
        return np.hstack([Phi, np.ones((Xs.shape[0], 1))])

    def fit(self, X, y):
        Xs = self._standardize_fit(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float)
        self.centers_, self.labels_ = self._kmeans_pp(Xs)
        self.sigmas_ = self._compute_sigmas(Xs, self.centers_, self.labels_)
        Phi = self._gaussian_phi(Xs)

        # Solucao fechada via Minimos Quadrados Regularizados (Ridge)
        K_plus_1 = Phi.shape[1]
        reg_eye = np.eye(K_plus_1)
        reg_eye[-1, -1] = 0.0  # nao regulariza o termo de bias
        A = Phi.T @ Phi + self.reg_lambda * reg_eye
        b = Phi.T @ y
        self.weights_ = np.linalg.solve(A, b)
        return self

    def predict_raw(self, X):
        Xs = self._standardize_transform(np.asarray(X, dtype=float))
        Phi = self._gaussian_phi(Xs)
        return Phi @ self.weights_

    def predict_score(self, X):
        return np.clip(self.predict_raw(X), 0.0, 1.0)


# ==============================================================================
# 2. BASELINE FISICO OFICIAL DO INPE (SETZER ET AL., 2017)
# ==============================================================================
def compute_inpe_rf(df):
    pse = df["pse_inmet"].values
    ur = df["ur_min"].values
    tmax = df["temp_max"].values
    A = 1.5
    rad = np.deg2rad(np.minimum(A * pse, 180.0) - 90.0)
    rb = 0.9 * (1.0 + np.sin(rad)) / 2.0
    ru = rb * np.maximum(0.0, 1.3 - 0.006 * ur)
    rf = np.clip(ru * (0.4 + 0.02 * tmax), 0.0, 1.0)
    return rf


def bootstrap_auc_ci(y_true, y_score, n_boot=250, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def eval_binary(y_true, y_score, fixed_thr=None):
    auc = float(roc_auc_score(y_true, y_score))
    ci_lo, ci_hi = bootstrap_auc_ci(y_true, y_score)
    pr_auc = float(average_precision_score(y_true, y_score))

    # Busca corte otimo de F1 no proprio conjunto (para 2025)
    best_f1, best_thr = -1.0, 0.5
    for thr in np.linspace(0.05, 0.90, 171):
        pred = (y_score >= thr).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = float(f1), float(thr)

    thr_eval = fixed_thr if fixed_thr is not None else best_thr
    pred = (y_score >= thr_eval).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "auc_roc": round(auc, 4),
        "auc_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "pr_auc": round(pr_auc, 4),
        "threshold": round(thr_eval, 4),
        "opt_threshold": round(best_thr, 4),
        "opt_f1": round(best_f1, 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "specificity": round(float(tn / (tn + fp)), 4),
        "accuracy": round(float((tp + tn) / len(y_true)), 4),
        "cm": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
    }


def add_features(df):
    d = df.copy()
    d["mes_sin"] = np.sin(2.0 * np.pi * d["mes"] / 12.0)
    d["mes_cos"] = np.cos(2.0 * np.pi * d["mes"] / 12.0)
    d["log_precip"] = np.log1p(np.maximum(d["precip_mm"], 0.0))
    return d


# ==============================================================================
# 3. FIGURA 1: CONCEITO DIDATICO (1D APROXIMACAO + 2D NAO LINEARIDADE)
# ==============================================================================
def make_fig1_concept():
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # --- Painel (a): Aproximacao de funcao 1D por soma de Gaussianas ---
    ax = axes[0]
    rng = np.random.default_rng(7)
    x_grid = np.linspace(0, 2 * np.pi, 300)[:, None]
    y_true_fn = np.sin(x_grid[:, 0]) + 0.35 * np.cos(2.2 * x_grid[:, 0])
    x_tr = np.linspace(0.15, 2 * np.pi - 0.15, 36)[:, None]
    y_tr = np.sin(x_tr[:, 0]) + 0.35 * np.cos(2.2 * x_tr[:, 0]) + rng.normal(0, 0.08, size=len(x_tr))

    rbf_1d = RBFNetwork(n_centers=6, sigma_mode="haykin", sigma_scale=1.1, reg_lambda=1e-3, seed=7)
    rbf_1d.fit(x_tr, y_tr)
    y_hat = rbf_1d.predict_raw(x_grid)

    # Plota cada Gaussiana ponderada w_j * phi_j(x)
    Xs_grid = rbf_1d._standardize_transform(x_grid)
    Phi_grid = rbf_1d._gaussian_phi(Xs_grid)
    for j in range(rbf_1d.n_centers):
        comp = rbf_1d.weights_[j] * Phi_grid[:, j]
        ax.plot(x_grid[:, 0], comp, linestyle="--", linewidth=1.1, alpha=0.55,
                label="Gaussianas ponderadas $w_j\\phi_j(x)$" if j == 0 else None)

    ax.scatter(x_tr[:, 0], y_tr, s=24, color="#334155", alpha=0.75, zorder=4, label="Dados ruidosos")
    ax.plot(x_grid[:, 0], y_true_fn, color="#94a3b8", linewidth=2.0, linestyle=":", label="Função real")
    ax.plot(x_grid[:, 0], y_hat, color="#0f766e", linewidth=2.6, zorder=5, label="Saída RBF ($\\Sigma w_j\\phi_j + b$)")
    ax.set_title("(a) Regressão RBF: Soma de Gaussianas Locais")
    ax.set_xlabel("Entrada x")
    ax.set_ylabel("Saída y")
    ax.legend(fontsize=8.2, loc="upper right", frameon=True, framealpha=0.92)

    # --- Painel (b): Separacao nao linear 2D (Circulos Concentricos) ---
    ax = axes[1]
    n_pts = 220
    angles = rng.uniform(0, 2 * np.pi, n_pts)
    r_in = rng.normal(0.55, 0.14, n_pts // 2)
    r_out = rng.normal(1.55, 0.17, n_pts // 2)
    X_in = np.c_[r_in * np.cos(angles[:n_pts // 2]), r_in * np.sin(angles[:n_pts // 2])]
    X_out = np.c_[r_out * np.cos(angles[n_pts // 2:]), r_out * np.sin(angles[n_pts // 2:])]
    X_2d = np.vstack([X_in, X_out])
    y_2d = np.array([1] * (n_pts // 2) + [0] * (n_pts // 2))

    # Linear vs RBF
    lr_2d = LogisticRegression().fit(X_2d, y_2d)
    acc_lin = float((lr_2d.predict(X_2d) == y_2d).mean())

    rbf_2d = RBFNetwork(n_centers=8, sigma_mode="haykin", sigma_scale=1.0, reg_lambda=1e-2, seed=42)
    rbf_2d.fit(X_2d, y_2d)
    acc_rbf = float(((rbf_2d.predict_score(X_2d) >= 0.5).astype(int) == y_2d).mean())

    gx, gy = np.meshgrid(np.linspace(-2.2, 2.2, 180), np.linspace(-2.2, 2.2, 180))
    grid_2d = np.c_[gx.ravel(), gy.ravel()]
    zz = rbf_2d.predict_score(grid_2d).reshape(gx.shape)

    ax.contourf(gx, gy, zz, levels=np.linspace(0, 1, 15), cmap="RdYlBu_r", alpha=0.38)
    ax.contour(gx, gy, zz, levels=[0.5], colors=["#0f172a"], linewidths=2.2)

    # Fronteira linear (falha)
    zz_lin = lr_2d.predict_proba(grid_2d)[:, 1].reshape(gx.shape)
    ax.contour(gx, gy, zz_lin, levels=[0.5], colors=["#dc2626"], linestyles="--", linewidths=1.8)

    ax.scatter(X_out[:, 0], X_out[:, 1], s=22, c="#1d4ed8", edgecolor="white", linewidth=0.4, label="Classe 0 (externa)")
    ax.scatter(X_in[:, 0], X_in[:, 1], s=24, c="#dc2626", edgecolor="white", linewidth=0.4, label="Classe 1 (interna)")
    # Plota centros da RBF no espaco original
    c_orig = rbf_2d.centers_ * rbf_2d.std_ + rbf_2d.mean_
    ax.scatter(c_orig[:, 0], c_orig[:, 1], s=95, marker="*", c="#f59e0b", edgecolor="#0f172a",
               linewidth=0.9, zorder=6, label="Centros K-Means ($c_j$)")

    ax.set_title(f"(b) Classificação 2D: Linear ({acc_lin*100:.0f}%) vs. RBF ({acc_rbf*100:.0f}%)")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.legend(fontsize=8.0, loc="upper right", frameon=True, framealpha=0.92)
    ax.text(-2.08, -2.04, "Linha tracejada vermelha: fronteira linear (falha)\nLinha preta contínua: fronteira circular RBF",
            fontsize=7.8, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e1", alpha=0.92))

    plt.tight_layout()
    out = FIG_DIR / "fig1_rbf_conceito_2d_1d.png"
    plt.savefig(out, dpi=240, bbox_inches="tight")
    plt.close()
    print(f"Salvo: {out}")


# ==============================================================================
# 4. PIPELINE PRINCIPAL COM DADOS REAIS DA AMAZONIA (2025 -> 2026 OOT)
# ==============================================================================
def main():
    make_fig1_concept()

    d25 = add_features(pd.read_csv(DATA_DIR / "dataset_diario_amazonia_2025.csv"))
    d26 = add_features(pd.read_csv(DATA_DIR / "dataset_diario_amazonia_2026_jan_out.csv"))

    y25 = d25["fogo_25km"].values.astype(int)
    y26 = d26["fogo_25km"].values.astype(int)

    feats_3 = ["temp_max", "ur_min", "pse_inmet"]
    feats_9 = [
        "temp_max", "temp_mean", "ur_min", "ur_mean",
        "log_precip", "dsc_inmet", "pse_inmet", "mes_sin", "mes_cos"
    ]

    X25_3, X26_3 = d25[feats_3].values, d26[feats_3].values
    X25_9, X26_9 = d25[feats_9].values, d26[feats_9].values

    # --- 1) Baseline fisico INPE ---
    inpe_25 = compute_inpe_rf(d25)
    inpe_26 = compute_inpe_rf(d26)

    # --- 2) Baseline Linear (Regressao Logistica 9 vars, padronizada) ---
    mu9 = X25_9.mean(axis=0); sd9 = X25_9.std(axis=0)
    lr_9 = LogisticRegression(max_iter=1000).fit((X25_9 - mu9) / sd9, y25)
    lin25_9 = lr_9.predict_proba((X25_9 - mu9) / sd9)[:, 1]
    lin26_9 = lr_9.predict_proba((X26_9 - mu9) / sd9)[:, 1]

    # --- 3) Validacao Cruzada 5-Fold em 2025 para escolher K e sigma (ANTI-PERGUNTAS!) ---
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    K_list = [3, 5, 10, 15, 25, 40, 60, 100, 150, 250]
    k_sensitivity = []
    for K in K_list:
        cv_aucs = []
        tr_aucs = []
        for tr_i, va_i in skf.split(X25_9, y25):
            m = RBFNetwork(n_centers=K, sigma_mode="haykin", sigma_scale=1.0, reg_lambda=1.0, seed=42)
            m.fit(X25_9[tr_i], y25[tr_i])
            tr_aucs.append(roc_auc_score(y25[tr_i], m.predict_score(X25_9[tr_i])))
            cv_aucs.append(roc_auc_score(y25[va_i], m.predict_score(X25_9[va_i])))
        # Treina em todo 2025 e testa fora da amostra em 2026
        m_full = RBFNetwork(n_centers=K, sigma_mode="haykin", sigma_scale=1.0, reg_lambda=1.0, seed=42).fit(X25_9, y25)
        oot_auc = float(roc_auc_score(y26, m_full.predict_score(X26_9)))
        k_sensitivity.append({
            "K": K,
            "train_auc": round(float(np.mean(tr_aucs)), 4),
            "cv_auc": round(float(np.mean(cv_aucs)), 4),
            "oot2026_auc": round(oot_auc, 4),
        })

    # Sensibilidade da largura sigma (com K=40)
    sigma_scales = [0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 4.5]
    sigma_sensitivity = []
    for sc in sigma_scales:
        cv_aucs = []
        tr_aucs = []
        for tr_i, va_i in skf.split(X25_9, y25):
            m = RBFNetwork(n_centers=40, sigma_mode="haykin", sigma_scale=sc, reg_lambda=1.0, seed=42)
            m.fit(X25_9[tr_i], y25[tr_i])
            tr_aucs.append(roc_auc_score(y25[tr_i], m.predict_score(X25_9[tr_i])))
            cv_aucs.append(roc_auc_score(y25[va_i], m.predict_score(X25_9[va_i])))
        m_full = RBFNetwork(n_centers=40, sigma_mode="haykin", sigma_scale=sc, reg_lambda=1.0, seed=42).fit(X25_9, y25)
        oot_auc = float(roc_auc_score(y26, m_full.predict_score(X26_9)))
        sigma_sensitivity.append({
            "sigma_scale": sc,
            "train_auc": round(float(np.mean(tr_aucs)), 4),
            "cv_auc": round(float(np.mean(cv_aucs)), 4),
            "oot2026_auc": round(oot_auc, 4),
        })

    # Comparacao Haykin vs Local sigma e efeito de lambda (regularizacao)
    m_local = RBFNetwork(n_centers=40, sigma_mode="local", sigma_scale=1.5, reg_lambda=1.0, seed=42).fit(X25_9, y25)
    auc_local_26 = float(roc_auc_score(y26, m_local.predict_score(X26_9)))

    # Escolhe melhor K e sigma_scale pela CV de 2025 (sem olhar 2026!)
    best_k_entry = max(k_sensitivity, key=lambda r: r["cv_auc"])
    best_K = best_k_entry["K"]
    # Refina sigma_scale via CV no best_K
    best_sc, best_cv = 1.0, -1.0
    for sc in [0.7, 0.85, 1.0, 1.25, 1.5, 2.0]:
        aucs = []
        for tr_i, va_i in skf.split(X25_9, y25):
            m = RBFNetwork(n_centers=best_K, sigma_mode="haykin", sigma_scale=sc, reg_lambda=1.0, seed=42)
            m.fit(X25_9[tr_i], y25[tr_i])
            aucs.append(roc_auc_score(y25[va_i], m.predict_score(X25_9[va_i])))
        if np.mean(aucs) > best_cv:
            best_cv = float(np.mean(aucs))
            best_sc = sc

    # --- 4) Modelos RBF finais treinados em 2025 e congelados para 2026 ---
    rbf_3 = RBFNetwork(n_centers=25, sigma_mode="haykin", sigma_scale=1.0, reg_lambda=1.0, seed=42).fit(X25_3, y25)
    rbf_9 = RBFNetwork(n_centers=best_K, sigma_mode="haykin", sigma_scale=best_sc, reg_lambda=1.0, seed=42).fit(X25_9, y25)

    p25_rbf3, p26_rbf3 = rbf_3.predict_score(X25_3), rbf_3.predict_score(X26_3)
    p25_rbf9, p26_rbf9 = rbf_9.predict_score(X25_9), rbf_9.predict_score(X26_9)

    # CV 5-fold out-of-fold predictions em 2025 (avaliacao honesta sem overfitting)
    oof_rbf3 = np.zeros(len(y25))
    oof_rbf9 = np.zeros(len(y25))
    oof_lin9 = np.zeros(len(y25))
    for tr_i, va_i in skf.split(X25_9, y25):
        oof_rbf3[va_i] = RBFNetwork(n_centers=25, sigma_mode="haykin", sigma_scale=1.0, reg_lambda=1.0, seed=42).fit(X25_3[tr_i], y25[tr_i]).predict_score(X25_3[va_i])
        oof_rbf9[va_i] = RBFNetwork(n_centers=best_K, sigma_mode="haykin", sigma_scale=best_sc, reg_lambda=1.0, seed=42).fit(X25_9[tr_i], y25[tr_i]).predict_score(X25_9[va_i])
        mu_f = X25_9[tr_i].mean(axis=0); sd_f = X25_9[tr_i].std(axis=0)
        lr_f = LogisticRegression(max_iter=1000).fit((X25_9[tr_i] - mu_f) / sd_f, y25[tr_i])
        oof_lin9[va_i] = lr_f.predict_proba((X25_9[va_i] - mu_f) / sd_f)[:, 1]

    # Metricas 2025 (Out-of-Fold CV 5x) -> define corte congelado para 2026!
    res_25 = {
        "inpe_det": eval_binary(y25, inpe_25),
        "linear_9vars": eval_binary(y25, oof_lin9),
        "rbf_3vars": eval_binary(y25, oof_rbf3),
        "rbf_9vars": eval_binary(y25, oof_rbf9),
    }

    # Metricas 2026 Out-of-Time usando os cortes CONGELADOS de 2025!
    res_26 = {
        "inpe_det": eval_binary(y26, inpe_26, fixed_thr=res_25["inpe_det"]["opt_threshold"]),
        "inpe_det_op040": eval_binary(y26, inpe_26, fixed_thr=0.40),
        "linear_9vars": eval_binary(y26, lin26_9, fixed_thr=res_25["linear_9vars"]["opt_threshold"]),
        "rbf_3vars": eval_binary(y26, p26_rbf3, fixed_thr=res_25["rbf_3vars"]["opt_threshold"]),
        "rbf_9vars": eval_binary(y26, p26_rbf9, fixed_thr=res_25["rbf_9vars"]["opt_threshold"]),
    }

    # Crise de Outubro de 2026 (mes == 10)
    oct_mask = (d26["mes"].values == 10)
    y26_oct = y26[oct_mask]
    res_oct26 = {
        "n_days": int(oct_mask.sum()),
        "n_pos": int(y26_oct.sum()),
        "inpe_det_op040": eval_binary(y26_oct, inpe_26[oct_mask], fixed_thr=0.40),
        "linear_9vars": eval_binary(y26_oct, lin26_9[oct_mask], fixed_thr=res_25["linear_9vars"]["opt_threshold"]),
        "rbf_9vars": eval_binary(y26_oct, p26_rbf9[oct_mask], fixed_thr=res_25["rbf_9vars"]["opt_threshold"]),
    }

    # Salva JSON completo
    summary = {
        "dataset": {
            "n_2025": int(len(d25)),
            "pos_2025": int(y25.sum()),
            "stations_2025": int(d25["wmo"].nunique()),
            "n_2026": int(len(d26)),
            "pos_2026": int(y26.sum()),
            "stations_2026": int(d26["wmo"].nunique()),
            "feats_3": feats_3,
            "feats_9": feats_9,
        },
        "chosen_rbf9_hyperparams": {
            "K": int(best_K),
            "sigma_mode": "haykin",
            "sigma_scale": float(best_sc),
            "sigma_value": round(float(rbf_9.sigmas_[0]), 4),
            "reg_lambda": 1.0,
            "local_sigma_oot2026_auc": round(auc_local_26, 4),
        },
        "metrics_2025_cv5": res_25,
        "metrics_2026_oot": res_26,
        "metrics_oct2026_crisis": res_oct26,
        "k_sensitivity": k_sensitivity,
        "sigma_sensitivity": sigma_sensitivity,
    }
    with open(RES_DIR / "metricas_rbf.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print("Metricas salvas em results/metricas_rbf.json")
    print(f"Chosen RBF-9: K={best_K}, sigma_scale={best_sc}, sigma={rbf_9.sigmas_[0]:.3f}")
    print("2025 CV-5 AUC -> INPE:", res_25["inpe_det"]["auc_roc"],
          "| Linear-9:", res_25["linear_9vars"]["auc_roc"],
          "| RBF-3:", res_25["rbf_3vars"]["auc_roc"],
          "| RBF-9:", res_25["rbf_9vars"]["auc_roc"])
    print("2026 OOT  AUC -> INPE:", res_26["inpe_det"]["auc_roc"],
          "| Linear-9:", res_26["linear_9vars"]["auc_roc"],
          "| RBF-3:", res_26["rbf_3vars"]["auc_roc"],
          "| RBF-9:", res_26["rbf_9vars"]["auc_roc"])
    print("2026 OOT  F1  -> INPE(0.40):", res_26["inpe_det_op040"]["f1"],
          "| INPE(opt):", res_26["inpe_det"]["f1"],
          "| Linear-9:", res_26["linear_9vars"]["f1"],
          "| RBF-3:", res_26["rbf_3vars"]["f1"],
          "| RBF-9:", res_26["rbf_9vars"]["f1"])
    print("Oct/2026  Rec -> INPE(0.40):", res_oct26["inpe_det_op040"]["recall"],
          "| Linear-9:", res_oct26["linear_9vars"]["recall"],
          "| RBF-9:", res_oct26["rbf_9vars"]["recall"])

    # ==========================================================================
    # FIGURA 2: CURVAS ROC (2025 CV e 2026 OOT) + BARRAS COMPARATIVAS
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))

    for ax, (title, y_t, curves) in zip(axes, [
        ("(a) Validação Cruzada 5-Fold (Ciclo 2025, N = 7.070)", y25, [
            ("RBF (9 variáveis)", oof_rbf9, "#0f766e", "-", 2.6),
            ("RBF (3 variáveis)", oof_rbf3, "#0284c7", "-.", 2.1),
            ("Modelo Linear (9 vars)", oof_lin9, "#f59e0b", "--", 2.0),
            ("INPE Físico Determinístico", inpe_25, "#dc2626", ":", 2.0),
        ]),
        ("(b) Teste Fora da Amostra (Jan–Out/2026, N = 6.605)", y26, [
            ("RBF (9 variáveis)", p26_rbf9, "#0f766e", "-", 2.6),
            ("RBF (3 variáveis)", p26_rbf3, "#0284c7", "-.", 2.1),
            ("Modelo Linear (9 vars)", lin26_9, "#f59e0b", "--", 2.0),
            ("INPE Físico Determinístico", inpe_26, "#dc2626", ":", 2.0),
        ]),
    ]):
        for lbl, sc, col, ls, lw in curves:
            fpr, tpr, _ = roc_curve(y_t, sc)
            auc_v = roc_auc_score(y_t, sc)
            ax.plot(fpr, tpr, label=f"{lbl} (AUC = {auc_v:.3f})", color=col, linestyle=ls, linewidth=lw)
        ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1.0)
        ax.set_title(title)
        ax.set_xlabel("Taxa de Falsos Positivos (1 - Especificidade)")
        ax.set_ylabel("Taxa de Verdadeiros Positivos (Sensibilidade)")
        ax.legend(loc="lower right", fontsize=8.8, frameon=True, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_resultados_roc_comparativo.png", dpi=240, bbox_inches="tight")
    plt.close()

    # ==========================================================================
    # FIGURA 3: SENSIBILIDADE DE K E SIGMA (ANTI-PERGUNTAS!)
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # (a) Numero de centros K
    ax = axes[0]
    ks = [r["K"] for r in k_sensitivity]
    ax.plot(ks, [r["train_auc"] for r in k_sensitivity], "o--", color="#64748b", linewidth=1.8, label="Treino 2025")
    ax.plot(ks, [r["cv_auc"] for r in k_sensitivity], "s-", color="#0284c7", linewidth=2.3, label="Validação CV-5 (2025)")
    ax.plot(ks, [r["oot2026_auc"] for r in k_sensitivity], "^-", color="#0f766e", linewidth=2.5, label="Fora da Amostra (2026)")
    ax.axvline(best_K, color="#f59e0b", linestyle=":", linewidth=2.0, label=f"K escolhido = {best_K}")
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0.842, 0.892)
    ax.set_title("(a) Efeito do Número de Centros (K)")
    ax.set_xlabel("Número de Neurônios Radiais K (escala log)")
    ax.set_ylabel("AUC-ROC")
    ax.legend(fontsize=8.2, loc="upper left", frameon=True, framealpha=0.94)
    ax.annotate("Underfitting\n(poucos centros)", xy=(3.1, k_sensitivity[0]["cv_auc"]),
                xytext=(5.5, 0.8455), fontsize=8.0, color="#334155",
                arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2))
    ax.annotate("Overfitting\n(K alto memoriza treino)", xy=(245, k_sensitivity[-1]["oot2026_auc"]),
                xytext=(68, 0.8465), fontsize=8.0, color="#b91c1c",
                arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2))

    # (b) Largura sigma
    ax = axes[1]
    scs = [r["sigma_scale"] for r in sigma_sensitivity]
    ax.plot(scs, [r["train_auc"] for r in sigma_sensitivity], "o--", color="#64748b", linewidth=1.8, label="Treino 2025")
    ax.plot(scs, [r["cv_auc"] for r in sigma_sensitivity], "s-", color="#0284c7", linewidth=2.3, label="Validação CV-5 (2025)")
    ax.plot(scs, [r["oot2026_auc"] for r in sigma_sensitivity], "^-", color="#0f766e", linewidth=2.5, label="Fora da Amostra (2026)")
    ax.axvline(1.0, color="#dc2626", linestyle=":", linewidth=1.8, label="Haykin padrão (1.0x)")
    ax.set_title("(b) Efeito da Largura das Gaussianas ($\\sigma$)")
    ax.set_xlabel("Multiplicador sobre $\\sigma_{\\text{Haykin}} = d_{\\max}/\\sqrt{2K}$")
    ax.set_ylabel("AUC-ROC")
    ax.legend(fontsize=8.2, loc="lower right", frameon=True, framealpha=0.94)
    ax.annotate("Picos isolados\n($\\sigma$ muito estreito)", xy=(0.25, sigma_sensitivity[0]["oot2026_auc"]),
                xytext=(1.15, 0.812), fontsize=8.0, color="#b91c1c",
                arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2))

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_sensibilidade_K_sigma.png", dpi=240, bbox_inches="tight")
    plt.close()

    # ==========================================================================
    # FIGURA 4: PROTOTIPOS CLIMATICOS APRENDIDOS PELO K-MEANS + PESOS w_j
    # ==========================================================================
    fig, ax = plt.subplots(figsize=(10.5, 4.7))
    # Usa RBF de 3 variaveis (K=25) para visualizacao 2D ultra clara em (UR_min, PSE)
    c_orig_3 = rbf_3.centers_ * rbf_3.std_ + rbf_3.mean_
    w_3 = rbf_3.weights_[:-1]

    # Fundo: pontos reais de 2025
    no_fire = y25 == 0
    fire = y25 == 1
    ax.scatter(d25.loc[no_fire, "ur_min"], d25.loc[no_fire, "pse_inmet"],
               s=8, alpha=0.14, color="#64748b", label="Dias sem foco (2025)")
    ax.scatter(d25.loc[fire, "ur_min"], d25.loc[fire, "pse_inmet"],
               s=10, alpha=0.22, color="#ef4444", label="Dias com foco (2025)")

    # Centros K-Means coloridos pelo peso aprendido w_j
    vmax = max(abs(w_3.min()), abs(w_3.max()))
    sc = ax.scatter(c_orig_3[:, 1], c_orig_3[:, 2], c=w_3, cmap="RdYlBu_r",
                    vmin=-vmax, vmax=vmax, s=210, edgecolor="#0f172a", linewidth=1.3, zorder=6,
                    label="Centros RBF $c_j$ (cor = peso $w_j$)")
    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Peso sináptico aprendido $w_j$ (camada de saída)")

    ax.invert_xaxis()  # umidade caindo para a direita (mais seco -> direita)
    ax.set_title("Mapa dos 25 Protótipos Climáticos Aprendidos pelo K-Means e seus Pesos $w_j$")
    ax.set_xlabel("Umidade Relativa Mínima — $UR_{\\min}$ (%) [decrescente: mais seco à direita]")
    ax.set_ylabel("Período de Secura Equivalente — PSE (dias)")
    ax.legend(loc="upper left", fontsize=9.0, frameon=True, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_prototipos_centros_rbf.png", dpi=240, bbox_inches="tight")
    plt.close()

    # ==========================================================================
    # FIGURA 5: ESTUDO DE CASO NA CRISE DE OUTUBRO/2026 (PARINTINS e PACAJA)
    # ==========================================================================
    d26_eval = d26.copy()
    d26_eval["rbf9"] = p26_rbf9
    d26_eval["inpe_det"] = inpe_26
    d26_eval["date_dt"] = pd.to_datetime(d26_eval["date"])
    d26_oct_df = d26_eval[d26_eval["mes"] == 10].copy()
    d26_oct_df["dia"] = d26_oct_df["date_dt"].dt.day

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    thr_rbf9 = res_25["rbf_9vars"]["opt_threshold"]

    for ax, (wmo_code, titulo) in zip(axes, [
        ("A123", "Parintins (AM, A123) — Outubro/2026"),
        ("A210", "Pacajá (PA, A210) — Outubro/2026"),
    ]):
        sub = d26_oct_df[d26_oct_df["wmo"] == wmo_code].sort_values("dia")
        ax2 = ax.twinx()
        ax.bar(sub["dia"], sub["n_focos_25km"], color="#fca5a5", alpha=0.65, width=0.72, label="Focos INPE/dia (25 km)")
        ax2.plot(sub["dia"], sub["rbf9"], "-o", color="#0f766e", linewidth=2.3, markersize=4.0, label="Rede RBF (9 vars)")
        ax2.plot(sub["dia"], sub["inpe_det"], "--s", color="#334155", linewidth=1.6, markersize=3.2, alpha=0.85, label="INPE Determinístico")
        ax2.axhline(thr_rbf9, color="#f59e0b", linestyle=":", linewidth=1.5, label=f"Limiar RBF ({thr_rbf9:.2f})")

        ax.set_title(titulo)
        ax.set_xlabel("Dia de Outubro de 2026")
        ax.set_ylabel("Nº de Focos Diários (25 km)", color="#b91c1c")
        ax2.set_ylabel("Índice de Risco (0 a 1)", color="#0f766e")
        ax2.set_ylim(-0.02, 1.08)
        ax2.spines["top"].set_visible(False)

        if wmo_code == "A123":
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax2.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.8, frameon=True, framealpha=0.93)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_crise_outubro_2026_rbf.png", dpi=240, bbox_inches="tight")
    plt.close()

    # ==========================================================================
    # FIGURA 6: MATRIZES DE CONFUSAO (2026 OOT) + COMPARATIVO DE METRICAS
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    # (a) Matriz de Confusao da RBF-9 em 2026 OOT
    ax = axes[0]
    cm = res_26["rbf_9vars"]["cm"]
    mat = np.array([[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]])
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predito: Sem Fogo", "Predito: Com Fogo"])
    ax.set_yticklabels(["Real: Sem Fogo", "Real: Com Fogo"])
    ax.set_title(f"(a) Matriz de Confusão — RBF 9 vars (2026 OOT, corte {thr_rbf9:.2f})")
    total = mat.sum()
    for i in range(2):
        for j in range(2):
            v = mat[i, j]
            col = "white" if v > mat.max() * 0.55 else "#0f172a"
            ax.text(j, i, f"{v:,}\n({v/total*100:.1f}%)".replace(",", "."),
                    ha="center", va="center", color=col, fontsize=11, fontweight="bold")
    ax.grid(False)

    # (b) Barras comparativas em 2026 OOT
    ax = axes[1]
    models = ["INPE\n(corte 0,40)", "Linear\n(9 vars)", "RBF\n(3 vars)", "RBF\n(9 vars)"]
    aucs = [res_26["inpe_det"]["auc_roc"], res_26["linear_9vars"]["auc_roc"],
            res_26["rbf_3vars"]["auc_roc"], res_26["rbf_9vars"]["auc_roc"]]
    f1s = [res_26["inpe_det_op040"]["f1"], res_26["linear_9vars"]["f1"],
           res_26["rbf_3vars"]["f1"], res_26["rbf_9vars"]["f1"]]
    recs = [res_26["inpe_det_op040"]["recall"], res_26["linear_9vars"]["recall"],
            res_26["rbf_3vars"]["recall"], res_26["rbf_9vars"]["recall"]]

    x = np.arange(len(models))
    w = 0.25
    b1 = ax.bar(x - w, aucs, width=w, color="#0f766e", label="AUC-ROC")
    b2 = ax.bar(x, f1s, width=w, color="#0284c7", label="F1-Score")
    b3 = ax.bar(x + w, recs, width=w, color="#f59e0b", label="Sensibilidade")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.014, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.13)
    ax.set_ylabel("Pontuação (0 a 1)")
    ax.set_title("(b) Desempenho Fora da Amostra — Jan–Out/2026")
    ax.legend(loc="upper center", ncol=3, fontsize=8.4, frameon=True, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_matriz_confusao_e_calibracao.png", dpi=240, bbox_inches="tight")
    plt.close()
    print("Todas as 6 figuras geradas com sucesso em figures/!")


if __name__ == "__main__":
    main()
