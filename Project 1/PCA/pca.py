import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

folder = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(folder, "../data/data.csv"))

ids = df["id"]
X = df.drop(columns=["id"]).values

# centrare + covarianta
X_centered = X - X.mean(axis=0)
cov = np.cov(X_centered.T)

# EVD, sortam valorile proprii descrescator
eigvals, P = np.linalg.eigh(cov)
order = np.argsort(eigvals)[::-1]
eigvals = eigvals[order]
P = P[:, order]

explained = eigvals / eigvals.sum()
plt.bar(range(1, 38), explained)
plt.step(range(1, 38), np.cumsum(explained), where="mid", c="red")
plt.xlabel("componenta")
plt.ylabel("varianta explicata")
plt.show()

# proiectie + normalizare
X_norm = (X_centered @ P) / np.sqrt(eigvals)

# scor doar pe ultimele 4 componente (varianta mica)
n_last = 4
scores = np.sum(X_norm[:, -n_last:] ** 2, axis=1)

threshold = np.quantile(scores, 1 - 0.0015)
print("anomalii:", (scores > threshold).sum())

scores = (scores - scores.min()) / (scores.max() - scores.min())  # in [0, 1]

submission = pd.DataFrame({"id": ids, "score": scores})
submission.to_csv(os.path.join(folder, "submission_pca_last4.csv"), index=False)
