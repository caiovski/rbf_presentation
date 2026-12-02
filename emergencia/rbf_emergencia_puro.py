#!/usr/bin/env python3
"""
rbf_emergencia_puro.py — SCRIPT DE EMERGENCIA 100% PYTHON PURO (ZERO BIBLIOTECAS EXTERNAS!)
Roda em QUALQUER Linux Mint / Windows / Mac sem pip install e sem .venv:
    python3 rbf_emergencia_puro.py

Implementa uma Rede Neural RBF (Radial Basis Function) DO ZERO usando apenas:
    csv, math, random, os, time
Etapas:
  1. Carrega os dados reais da Amazonia (2025 treino -> 2026 teste fora da amostra)
  2. Padronizacao Z-score (media e desvio padrao do treino 2025)
  3. Estagio 1 (Nao supervisionado): K-Means para centros c_j + sigma de Haykin
  4. Estagio 2 (Supervisionado): Matriz Gaussiana Phi + Gauss-Jordan com regularizacao Ridge
  5. Avalia AUC-ROC, F1, Sensibilidade, Especificidade e Matriz de Confusao em 2026!
"""

import csv
import math
import os
import random
import time


def load_dataset(path):
    X, y = [], []
    with open(path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            mes = float(row["mes"])
            precip = max(0.0, float(row["precip_mm"]))
            feats = [
                float(row["temp_max"]),
                float(row["temp_mean"]),
                float(row["ur_min"]),
                float(row["ur_mean"]),
                math.log1p(precip),
                float(row["dsc_inmet"]),
                float(row["pse_inmet"]),
                math.sin(2.0 * math.pi * mes / 12.0),
                math.cos(2.0 * math.pi * mes / 12.0),
            ]
            X.append(feats)
            y.append(int(float(row["fogo_25km"])))
    return X, y


def fit_standardizer(X):
    n, d = len(X), len(X[0])
    means = [sum(row[j] for row in X) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((row[j] - means[j]) ** 2 for row in X) / n
        s = math.sqrt(var)
        stds.append(s if s > 1e-8 else 1.0)
    return means, stds


def apply_standardizer(X, means, stds):
    d = len(means)
    return [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in X]


def sq_dist(a, b):
    s = 0.0
    for i in range(len(a)):
        diff = a[i] - b[i]
        s += diff * diff
    return s


def kmeans_pure(Xs, K=25, max_iter=25, seed=42):
    rng = random.Random(seed)
    n, d = len(Xs), len(Xs[0])
    # Amostragem estratificada simples de subconjunto para acelerar K-Means puro
    sample = Xs if n <= 2000 else rng.sample(Xs, 2000)
    centers = [list(pt) for pt in rng.sample(sample, K)]

    for _ in range(max_iter):
        sums = [[0.0] * d for _ in range(K)]
        counts = [0] * K
        for x in sample:
            best_c = 0
            best_d = sq_dist(x, centers[0])
            for c in range(1, K):
                dist = sq_dist(x, centers[c])
                if dist < best_d:
                    best_d = dist
                    best_c = c
            counts[best_c] += 1
            for j in range(d):
                sums[best_c][j] += x[j]

        moved = 0.0
        for c in range(K):
            if counts[c] > 0:
                new_c = [sums[c][j] / counts[c] for j in range(d)]
                moved += sq_dist(centers[c], new_c)
                centers[c] = new_c
        if moved < 1e-4:
            break
    return centers


def haykin_sigma(centers, scale=1.0):
    K = len(centers)
    d_max = 0.0
    for i in range(K):
        for j in range(i + 1, K):
            d = math.sqrt(sq_dist(centers[i], centers[j]))
            if d > d_max:
                d_max = d
    return max(d_max / math.sqrt(2.0 * K), 0.15) * scale


def solve_linear_system(A, b):
    """Eliminacao Gaussiana com pivoteamento parcial (100% Python puro)."""
    m = len(b)
    M = [A[i][:] + [b[i]] for i in range(m)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12
        inv_d = 1.0 / diag
        for j in range(col, m + 1):
            M[col][j] *= inv_d
        for r in range(m):
            if r != col:
                f = M[r][col]
                if f != 0.0:
                    for j in range(col, m + 1):
                        M[r][j] -= f * M[col][j]
    return [M[i][m] for i in range(m)]


def compute_auc(y_true, y_score):
    pairs = sorted(zip(y_score, y_true), key=lambda p: p[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    rank_sum = 0.0
    for idx, (_, label) in enumerate(pairs, start=1):
        if label == 1:
            rank_sum += idx
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def main():
    t0 = time.time()
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p25 = os.path.join(base, "data", "dataset_diario_amazonia_2025.csv")
    p26 = os.path.join(base, "data", "dataset_diario_amazonia_2026_jan_out.csv")

    print("=" * 68)
    print("  REDE NEURAL RBF (100% PYTHON PURO — SEM BIBLIOTECAS EXTERNAS)")
    print("  Previsao de Risco de Queimadas na Amazonia (2025 -> 2026 OOT)")
    print("=" * 68)

    X25, y25 = load_dataset(p25)
    X26, y26 = load_dataset(p26)
    print(f"[1/4] Dados carregados: Treino 2025 = {len(X25)} dias | Teste 2026 = {len(X26)} dias")

    means, stds = fit_standardizer(X25)
    X25s = apply_standardizer(X25, means, stds)
    X26s = apply_standardizer(X26, means, stds)

    K = 25
    reg_lambda = 1.0
    centers = kmeans_pure(X25s, K=K, seed=42)
    sigma = haykin_sigma(centers, scale=1.25)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    print(f"[2/4] Estagio 1 (K-Means + Haykin): K = {K} centros | sigma = {sigma:.3f}")

    # Estagio 2: Monta (Phi^T Phi + lambda*I) e (Phi^T y) diretamente
    m = K + 1
    ATA = [[0.0] * m for _ in range(m)]
    ATy = [0.0] * m
    for x, target in zip(X25s, y25):
        phi = [math.exp(-sq_dist(x, c) * inv_2s2) for c in centers] + [1.0]
        for i in range(m):
            pi = phi[i]
            ATy[i] += pi * target
            for j in range(i, m):
                ATA[i][j] += pi * phi[j]
    for i in range(m):
        for j in range(i):
            ATA[i][j] = ATA[j][i]
        if i < K:
            ATA[i][i] += reg_lambda

    weights = solve_linear_system(ATA, ATy)
    print(f"[3/4] Estagio 2 (Minimos Quadrados Regularizados): {m} pesos resolvidos em forma fechada!")

    # Predicao fora da amostra em 2026
    scores_26 = []
    for x in X26s:
        s = weights[K]
        for c_idx, c in enumerate(centers):
            s += weights[c_idx] * math.exp(-sq_dist(x, c) * inv_2s2)
        scores_26.append(max(0.0, min(1.0, s)))

    auc_26 = compute_auc(y26, scores_26)
    thr = 0.35
    tp = fp = tn = fn = 0
    for yt, sc in zip(y26, scores_26):
        pred = 1 if sc >= thr else 0
        if yt == 1 and pred == 1: tp += 1
        elif yt == 0 and pred == 1: fp += 1
        elif yt == 0 and pred == 0: tn += 1
        else: fn += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    print(f"[4/4] RESULTADOS FORA DA AMOSTRA — JAN–OUT/2026 (N = {len(y26)} dias):")
    print(f"      AUC-ROC        : {auc_26:.4f}")
    print(f"      F1-Score ({thr:.2f}): {f1:.4f}")
    print(f"      Sensibilidade  : {rec*100:.1f}%")
    print(f"      Especificidade : {spec*100:.1f}%")
    print(f"      Matriz Confusao: TN={tn} | FP={fp} | FN={fn} | TP={tp}")
    print(f"      Tempo total    : {time.time() - t0:.2f}s (ZERO bibliotecas externas!)")
    print("=" * 68)


if __name__ == "__main__":
    main()
