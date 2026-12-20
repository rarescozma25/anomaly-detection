import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

folder = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(folder, "../data/data.csv"))
X = df.drop(columns=["id"]).values
features = df.columns[1:]

# scor PCA pe ultimele 4 componente
X_centered = X - X.mean(axis=0)
eigvals, P = np.linalg.eigh(np.cov(X_centered.T))
order = np.argsort(eigvals)[::-1]
eigvals = eigvals[order]
P = P[:, order]
X_norm = (X_centered @ P) / np.sqrt(eigvals)
scores = np.sum(X_norm[:, -4:] ** 2, axis=1)

top = np.argsort(-scores)[:200]

# z-score robust
med = np.median(X, axis=0)
iqr = np.percentile(X, 75, axis=0) - np.percentile(X, 25, axis=0)
Z = (X - med) / iqr

np.random.seed(42)
rest = np.random.choice(len(X), 200, replace=False)

# top 200 vs random pe fiecare feature
x = np.arange(len(features))
plt.figure(figsize=(14, 5))
plt.bar(x - 0.2, np.median(Z[top], axis=0), width=0.4, color="red", label="top 200")
plt.bar(x + 0.2, np.median(Z[rest], axis=0), width=0.4, color="blue", label="random")
plt.xticks(x, features, rotation=90)
plt.ylabel("z robust")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(folder, "semnatura.png"))
plt.show()

# f19 si f11 = cele mai deplasate in graficul de sus
plt.figure(figsize=(7, 6))
plt.scatter(df["f19"], df["f11"], s=1, c="lightgray", label="toate")
plt.scatter(df["f19"].values[top], df["f11"].values[top], s=10, c="red", label="top 200")
plt.xlabel("f19")
plt.ylabel("f11")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(folder, "scatter_top.png"))
plt.show()
