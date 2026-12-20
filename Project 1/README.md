# Methods

## How the three methods connect

Each method came from what the previous one showed:

1. **Isolation Forest** was the baseline. It looks at one feature at a time.
2. The **Mahalanobis distance** (which uses the covariance between features) did clearly better,
   so the anomalies are about **broken correlations**, not just extreme values on one feature.
   **PCA** split this distance into components and showed that the signal sits in the
   **last 4 components** (the ones with the smallest variance).
3. Looking at the points ranked highest by PCA showed that they all have **the same profile**.
   The **anomaly direction** method uses that profile directly.

## Choices shared by all scripts

- **Output in [0, 1]:** the scores are min-max scaled, `(s - min) / (max - min)`.
  This keeps the order of the points, and Average Precision depends only on the order, so the metric does not change.
- **Threshold `np.quantile(scores, 1 - 0.0015)`:** 0.0015 is the expected anomaly rate
  (the task says 0.1–0.2%, we use the middle). The threshold marks the top 0.15% (≈ 352 points) as anomalies,
  as in the labs. It is **only printed for information**: the submission contains the continuous scores, not 0/1 labels.

---

## 1. Isolation Forest (baseline): `Iforest/iforest.py`

**Idea:** build random trees. Each split picks a random feature and a random value between its min and max.
Anomalies are rare and different, so they get isolated after only a few splits.
Score = how quickly a point gets isolated (short average path → anomalous).

**Steps:**
1. Scale the data with `RobustScaler` (median / IQR).
2. Fit `pyod` `IForest` with 300 trees.
3. Use `decision_scores_` as the anomaly score.

**Choices:**
- **300 trees instead of the default 100:** the score is an average over trees, so more trees give a more stable ranking.
- **`RobustScaler` does not change the result for IForest.** The split value is drawn between the feature's min and max,
  so a linear rescaling of a feature produces the same splits. We checked it: scores with and without scaling
  have a rank correlation of 1.0. The scaling is kept only as standard preprocessing.

**Limitation:** every split uses one feature at a time. A point that is normal on every single feature,
but has an unusual *combination* of values, is hard to isolate. This is why it was the weakest method.

---

## 2. PCA on the last components: `PCA/pca.py`

**Idea:** PCA finds the directions in which the data varies, ordered from most to least variance.
Normal points follow the correlations between features, so they barely move along the
**low-variance directions** (the last components).
A point with a large value on such a direction breaks the usual correlations, so it is suspicious.

**Steps:**
1. Center the data and compute the covariance matrix Σ.
2. Eigen-decomposition: Σ = P Δ Pᵀ (`np.linalg.eigh`). `eigh` returns the eigenvalues in increasing order,
   so we sort them from largest to smallest.
3. Project the data: X' = X P, then divide each component by √λ (X' Δ^(-1/2)).
4. Score = sum of squared values on the **last 4** components only.

**Choices:**
- **Dividing by √λ:** without it, a deviation of 1 on a component with variance 0.15 would count as much as
  a deviation of 1 on a component with variance 211. After dividing, every component is measured in
  "its own standard deviations", so a small deviation on a quiet direction counts as much as it should.
- **Squared sum on all 37 components = the Mahalanobis distance** (the same as the Cholesky version from Lab 1).
  Keeping only the last components removes the 33 directions where normal data naturally varies a lot,
  and which would otherwise drown the signal.
- **Why exactly 4:**
  - The eigenvalue spectrum has a clear gap there: component 33 has λ = 0.90, component 34 has λ = 0.35.
    The last 4 components form a separate group with very small variance.
  - On the leaderboard, 4 also scored better than 3, 5, 10 or 37, so the choice based on the spectrum was confirmed.

---

## 3. Anomaly direction (PCA + refinement): `Directie/directie.py`

**Observation** (`Directie/analiza.py`): we compared the top 200 points found by PCA with 200 random points.
The random points sit around the median on every feature. The top points share **the same profile**:
`f19` is about 7 IQR above the median, `f11` and `f10` are about 6.5 and 4.5 IQR below, and several other features are shifted too.
In a plot of `f19` vs `f11`, many of them form a **separate cluster** away from the normal data.

So the anomalies are not scattered outliers. They are a small group **shifted in one common direction**.
This also explains why KNN failed in our tests: inside a cluster, each anomaly has close neighbours (other anomalies).

**Idea:** estimate that direction and score each point by how far it goes along it.

**Steps:**
1. Start with the PCA score from method 2.
2. Take the top K = 200 points as **pseudo-anomalies** (no real labels are used).
3. Compute their mean shift from the data center: d = mean(top) − μ.
4. Adjust the direction with the inverse covariance: w = Σ⁻¹ d.
5. New score = projection of every point on w: (x − μ) · w.
6. Repeat steps 2–5 five times.

**Choices:**
- **Why Σ⁻¹ d and not just d:** d says where the anomalies are, but some features are naturally noisy.
  Σ⁻¹ gives low weight to directions where normal data already varies a lot and high weight to directions
  where it barely varies. It also accounts for correlated features, so the same information is not counted twice.
  This is the same normalization as in the Mahalanobis distance, and the result is the Fisher (LDA) discriminant direction.
- **Why K = 200:** we expect about 350 anomalies. Taking fewer than that keeps the pseudo-anomalies "clean":
  the very top of the PCA ranking is the part most likely to be real anomalies.
  K = 100, 300 and 400 give almost the same top 350 (≥ 339 common points), so the result does not depend on K.
- **Why iterate:** the first top 200 also contains some normal points with extreme values. The new score pushes them down,
  so the next top 200 is cleaner and gives a better direction. After about 5 rounds the top 350 stops changing
  (348 of 350 points stay the same).
- **The score has a sign:** points shifted *in the direction* of the anomalies get high scores.
  Points shifted the opposite way get low scores, because the anomalies are shifted one way only.
- **Dividing by the standard deviation** in each round only keeps the numbers readable. It does not change the order.

**Why it beats PCA:**
- PCA flags points that are unusual in **any** way, so some normal points with extreme values also reach the top.
- The direction score is high only for points with the **same profile** as the anomalies,
  so extreme normal points are pushed down.
- It uses all 37 features, each with the right weight, not only the few that dominate the last PCA components.

**Check:** a histogram of the final score shows a separate group of a few hundred points, away from the main mass.
This matches the expected number of anomalies.

**Limitations:**
- It relies on the PCA top being mostly correct. With a bad starting score it would reinforce the mistakes.
- It finds one type of anomaly, the one with the common profile. Anomalies of a different kind would be missed.
