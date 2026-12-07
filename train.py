# Jalankan lokal: python train.py  -> menulis model.json (dipakai api/predict.py)
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

FEATURES = ["mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness"]
df = pd.read_csv("data.csv")
X, y = df[FEATURES], df["diagnosis"]  # 0 = ganas, 1 = jinak

# split dulu, baru scaling (hindari data leakage)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
sc = StandardScaler().fit(X_tr)
Z_tr, Z_te = sc.transform(X_tr), sc.transform(X_te)

errors = {}
for k in range(1, 41):
    errors[k] = 1 - KNeighborsClassifier(n_neighbors=k).fit(Z_tr, y_tr).score(Z_te, y_te)
best_k = min((k for k in errors if k % 2), key=errors.get)  # K ganjil: voting tidak seri
acc = 1 - errors[best_k]
print(f"K optimal={best_k} accuracy={acc:.4f}")
assert acc > 0.9

json.dump({
    "features": FEATURES,
    "examples": {"jinak": X[y == 1].median().round(3).tolist(), "ganas": X[y == 0].median().round(3).tolist()},
    "range": [[round(a, 2), round(b, 2)] for a, b in zip(X.min(), X.max())],
    "mean": sc.mean_.tolist(), "std": sc.scale_.tolist(),
    "k": best_k, "accuracy": round(acc, 4),
    "X": Z_tr.round(4).tolist(), "y": y_tr.tolist(),
}, open("model.json", "w"), separators=(",", ":"))
