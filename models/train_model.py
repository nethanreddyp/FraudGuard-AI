
import os
import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

# Reproducibility
np.random.seed(42)
torch.manual_seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset
df = pd.read_csv("data/creditcard.csv")

X = df.drop(columns=["Class"])
y = df["Class"]

# Keep a separate labelled test set for final evaluation only
X_train_all, X_test, y_train_all, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Only normal transactions are used for training
X_normal = X_train_all[y_train_all == 0]

X_train, X_val = train_test_split(
    X_normal, test_size=0.20, random_state=42
)

# Fit scaler only on normal training data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Keep training manageable on CPU
if len(X_train_scaled) > 60000:
    rng = np.random.default_rng(42)
    indices = rng.choice(
        len(X_train_scaled), 60000, replace=False
    )
    X_train_scaled = X_train_scaled[indices]

# Convert to PyTorch tensors
train_tensor = torch.tensor(
    X_train_scaled, dtype=torch.float32
)

train_loader = DataLoader(
    TensorDataset(train_tensor),
    batch_size=1024,
    shuffle=True
)


# Autoencoder architecture
class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        return self.decoder(encoded)


model = Autoencoder(X_train_scaled.shape[1]).to(DEVICE)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

# Train model using only normal transactions
EPOCHS = 8

print("Training Autoencoder...")
print("Device:", DEVICE)

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for (batch,) in train_loader:
        batch = batch.to(DEVICE)

        reconstructed = model(batch)
        loss = criterion(reconstructed, batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(batch)

    average_loss = total_loss / len(train_tensor)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Loss: {average_loss:.6f}"
    )


# Calculate reconstruction errors
def reconstruction_errors(data):
    model.eval()

    tensor = torch.tensor(
        data, dtype=torch.float32
    ).to(DEVICE)

    errors = []

    with torch.no_grad():
        for batch in tensor.split(2048):
            reconstructed = model(batch)

            batch_errors = torch.mean(
                (batch - reconstructed) ** 2,
                dim=1
            )

            errors.extend(batch_errors.cpu().numpy())

    return np.array(errors)


# Select threshold using normal validation data only
val_errors = reconstruction_errors(X_val_scaled)
threshold = float(np.quantile(val_errors, 0.995))

# Evaluate only on the held-out test set
test_errors = reconstruction_errors(X_test_scaled)
predictions = (test_errors > threshold).astype(int)

print("\nEvaluation on held-out test data")
print("Threshold:", threshold)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

# Save model and preprocessing information
os.makedirs("models", exist_ok=True)

torch.save(model.state_dict(), "models/autoencoder.pth")
joblib.dump(scaler, "models/scaler.pkl")

with open("models/config.json", "w") as f:
    json.dump({
        "input_dim": int(X.shape[1]),
        "threshold": threshold,
        "epochs": EPOCHS,
        "threshold_percentile": 99.5
    }, f, indent=4)

print("\nModel training completed!")
print("Saved autoencoder.pth")
print("Saved scaler.pkl")
print("Saved config.json")
