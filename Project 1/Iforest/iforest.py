import os
import pandas as pd
from sklearn.preprocessing import RobustScaler
from pyod.models.iforest import IForest

folder = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(folder, "../data/data.csv"))

ids = df["id"]
X = df.drop(columns=["id"]).values

# robust scaler pt ca avem outlieri mari in date
X = RobustScaler().fit_transform(X)

model = IForest(n_estimators=300, contamination=0.0015, random_state=42, n_jobs=-1)
model.fit(X)

scores = model.decision_scores_
scores = (scores - scores.min()) / (scores.max() - scores.min())  # in [0, 1]

print("anomalii:", model.labels_.sum())

submission = pd.DataFrame({"id": ids, "score": scores})
submission.to_csv(os.path.join(folder, "submission_iforest.csv"), index=False)
