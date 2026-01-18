import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# Sample dataset
data = {
    "ph": [7.0, 6.8, 8.2, 5.5, 9.0, 6.2, 7.5, 8.9, 5.8],
    "turbidity": [1, 2, 4, 6, 9, 5, 3, 8, 7],
    "conductivity": [250, 300, 450, 600, 800, 500, 350, 750, 650],
    "quality": [0, 0, 1, 2, 2, 1, 0, 2, 1]
}

# 0 = Safe, 1 = Moderately Unsafe, 2 = Unsafe

df = pd.DataFrame(data)

X = df[["ph", "turbidity", "conductivity"]]
y = df["quality"]

model = RandomForestClassifier()
model.fit(X, y)

pickle.dump(model, open("water_model.pkl", "wb"))

print("✅ 3-Class model trained and saved")
