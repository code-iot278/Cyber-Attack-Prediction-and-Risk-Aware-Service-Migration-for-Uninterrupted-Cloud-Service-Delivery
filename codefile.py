# ================================
# 🔥 PMARF FULL SINGLE CELL CODE
# ================================

import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

import torch
import torch.nn as nn
import torch.optim as optim

# ================================
# 1. LOAD DATA
# ================================
df = pd.read_csv("your_dataset.csv")   # <-- change path
label_col = "label"                   # <-- change label column

# ================================
# 2. PREPROCESSING
# ================================
X = df.drop(columns=[label_col])
y = df[label_col]

# Missing values
for col in X.columns:
    if X[col].dtype == 'object':
        X[col].fillna(X[col].mode()[0], inplace=True)
    else:
        X[col].replace([np.inf, -np.inf], np.nan, inplace=True)
        X[col].fillna(X[col].median(), inplace=True)

# Encoding
cat_cols = X.select_dtypes(include=['object']).columns
if len(cat_cols) > 0:
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    encoded = encoder.fit_transform(X[cat_cols])
    X = X.drop(columns=cat_cols)
    X = np.hstack([X.values, encoded])
else:
    X = X.values

# Normalization
scaler = MinMaxScaler()
X = scaler.fit_transform(X)
y = y.values

# ================================
# 3. RMVSCF FEATURE SELECTION
# ================================

# Mutual Information
mi = mutual_info_classif(X, y)
top_k = int(0.5 * len(mi))
idx = np.argsort(mi)[-top_k:]
X = X[:, idx]

# VIF Approximation
def compute_vif(X):
    vif = []
    for i in range(X.shape[1]):
        X_i = X[:, i]
        X_rest = np.delete(X, i, axis=1)
        model = RandomForestClassifier(n_estimators=10)
        model.fit(X_rest, (X_i > np.mean(X_i)))
        r2 = model.score(X_rest, (X_i > np.mean(X_i)))
        vif.append(1 / (1 - r2 + 1e-5))
    return np.array(vif)

while True:
    vif = compute_vif(X)
    if np.max(vif) > 5:
        X = np.delete(X, np.argmax(vif), axis=1)
    else:
        break

# RFE
model_fs = RandomForestClassifier(n_estimators=50)
rfe = RFE(model_fs, n_features_to_select=int(X.shape[1] * 0.5))
X = rfe.fit_transform(X, y)

# ================================
# 4. TSMCEN MODEL
# ================================
class TSMCEN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.embedding = nn.Linear(input_dim, 128)
        self.attn = nn.MultiheadAttention(128, 4, batch_first=True)
        self.cross = nn.Linear(128, 128)
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.embedding(x)
        attn_out, _ = self.attn(x, x, x)
        cross = torch.relu(self.cross(attn_out))
        out = self.fc(cross.mean(dim=1))
        return out

# ================================
# 5. TRAINING
# ================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

X_train = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
X_test = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

num_classes = len(np.unique(y))
model = TSMCEN(X.shape[1], num_classes)

optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(10):
    model.train()
    optimizer.zero_grad()
    out = model(X_train)
    loss = loss_fn(out, y_train)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch} Loss: {loss.item()}")

# ================================
# 6. EVALUATION
# ================================
model.eval()
preds = model(X_test).argmax(dim=1).numpy()

acc = accuracy_score(y_test, preds)
f1 = f1_score(y_test, preds, average='weighted')

print("\nAccuracy:", acc)
print("F1 Score:", f1)

# ================================
# 7. RSTE DECISION ENGINE
# ================================
sample = torch.tensor(X[0], dtype=torch.float32).unsqueeze(0).unsqueeze(1)
prob = torch.softmax(model(sample), dim=1).detach().numpy()[0]

latency = 0.3
resources = 0.7

severity = np.max(prob)
migration_cost = latency * 0.5 + (1 - resources)

reward_migrate = severity - migration_cost
reward_stay = -severity

decision = "MIGRATE" if reward_migrate > reward_stay else "STAY"

# ================================
# 8. FSLOETDE THRESHOLD
# ================================
fpr = 0.05
slo_violation = 0.2

threshold = 0.8 * np.exp(-(1 - fpr + slo_violation))

# ================================
# FINAL OUTPUT
# ================================
print("\nPrediction Probabilities:", prob)
print("Migration Decision:", decision)
print("Adaptive Threshold:", threshold)