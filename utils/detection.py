
import json
import joblib
import numpy as np
import torch
import torch.nn as nn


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
        return self.decoder(self.encoder(x))


def load_fraud_model():
    device = torch.device("cpu")

    with open("models/config.json") as f:
        config = json.load(f)

    scaler = joblib.load("models/scaler.pkl")

    model = Autoencoder(config["input_dim"])

    model.load_state_dict(
        torch.load(
            "models/autoencoder.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    return model, scaler, config["threshold"]


def detect_fraud(data, model, scaler, threshold):
    scaled_data = scaler.transform(data)

    tensor = torch.tensor(
        scaled_data,
        dtype=torch.float32
    )

    errors = []

    with torch.no_grad():
        for batch in tensor.split(2048):
            reconstructed = model(batch)

            error = torch.mean(
                (batch - reconstructed) ** 2,
                dim=1
            )

            errors.extend(error.numpy())

    errors = np.array(errors)

    predictions = (errors > threshold).astype(int)

    return predictions, errors
