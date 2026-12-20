import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

folder = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(folder, "../data/data.csv"))

ids = df["id"]
X = df.drop(columns=["id"]).values

mu = X.mean(axis=0)
X_centered = X - mu
cov = np.cov(X_centered.T)
inv_cov = np.linalg.inv(cov)

# scorul de start = PCA pe ultimele 4 componente
eigvals, P = np.linalg.eigh(cov)
order = np.argsort(eigvals)[::-1]
eigvals = eigvals[order]
P = P[:, order]
X_norm = (X_centered @ P) / np.sqrt(eigvals)
scores = np.sum(X_norm[:, -4:] ** 2, axis=1)

# top K = pseudo-anomalii -> directia lor fata de medie, inmultita cu cov^-1
# proiectam toate punctele pe directia asta si repetam
K = 200
for it in range(5):
    top = np.argsort(-scores)[:K]
    d = X[top].mean(axis=0) - mu
    w = inv_cov @ d
    scores = X_centered @ w
    scores = scores / scores.std()

plt.hist(scores, bins=200, log=True)
plt.xlabel("proiectie pe w")
plt.show()

threshold = np.quantile(scores, 1 - 0.0015)
print("anomalii:", (scores > threshold).sum())

scores = (scores - scores.min()) / (scores.max() - scores.min())  # in [0, 1]

submission = pd.DataFrame({"id": ids, "score": scores})
submission.to_csv(os.path.join(folder, "submission_directie.csv"), index=False)
