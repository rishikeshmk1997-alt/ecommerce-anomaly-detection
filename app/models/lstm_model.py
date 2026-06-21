import numpy as np
import joblib
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from app.config import (
    MODEL_DIR,
    LSTM_MODEL_FILE,
    LSTM_THRESHOLD_FILE,
    LSTM_EPOCHS,
    LSTM_BATCH_SIZE,
    LSTM_ENCODING_DIM,
    LSTM_LEARNING_RATE,
    LSTM_VALIDATION_SPLIT,
    LSTM_THRESHOLD_PERCENTILE,
    ALL_FEATURES,
)


class _LSTMAutoencoderNet(nn.Module):

    def __init__(self, n_features: int, encoding_dim: int):
        super().__init__()
        self.n_features = n_features
        self.encoding_dim = encoding_dim

        self.encoder_lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=encoding_dim,
            batch_first=True,
        )

        self.decoder_lstm = nn.LSTM(
            input_size=encoding_dim,
            hidden_size=encoding_dim,
            batch_first=True,
        )

        self.output_layer = nn.Linear(encoding_dim, n_features)

    def forward(self, x):
        _, (hidden, _) = self.encoder_lstm(x)
        decoder_input = hidden.permute(1, 0, 2)
        decoded, _ = self.decoder_lstm(decoder_input)
        output = self.output_layer(decoded)
        return output


class LSTMAutoencoder:

    def __init__(self):
        self.model = None
        self.threshold = None
        self.n_features = len(ALL_FEATURES)
        self.device = torch.device("cpu")

    def train(self, X_normal: np.ndarray) -> dict:
        print(f"[LSTM] Training on {X_normal.shape[0]} normal samples...")

        self.model = _LSTMAutoencoderNet(self.n_features, LSTM_ENCODING_DIM).to(self.device)
        print(f"[LSTM] Model architecture:\n{self.model}")

        X_tensor = torch.FloatTensor(X_normal).unsqueeze(1)

        n_val = int(len(X_tensor) * LSTM_VALIDATION_SPLIT)
        n_train = len(X_tensor) - n_val
        train_data = X_tensor[:n_train]
        val_data = X_tensor[n_train:]

        train_loader = DataLoader(
            TensorDataset(train_data, train_data),
            batch_size=LSTM_BATCH_SIZE,
            shuffle=True,
        )

        optimizer = torch.optim.Adam(self.model.parameters(), lr=LSTM_LEARNING_RATE)
        criterion = nn.MSELoss()

        train_losses = []
        val_losses = []

        for epoch in range(LSTM_EPOCHS):
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                output = self.model(batch_x)
                loss = criterion(output, batch_y)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_train_loss = epoch_loss / n_batches
            train_losses.append(avg_train_loss)

            self.model.eval()
            with torch.no_grad():
                val_output = self.model(val_data.to(self.device))
                val_loss = criterion(val_output, val_data.to(self.device)).item()
                val_losses.append(val_loss)

            print(f"  Epoch {epoch+1}/{LSTM_EPOCHS} — loss: {avg_train_loss:.6f}, val_loss: {val_loss:.6f}")

        self._set_threshold(X_tensor)

        final_loss = train_losses[-1]
        final_val_loss = val_losses[-1]

        print(f"[LSTM] Training complete. Loss: {final_loss:.6f}, Threshold: {self.threshold:.6f}")

        return {
            "epochs": LSTM_EPOCHS,
            "final_loss": round(float(final_loss), 6),
            "val_loss": round(float(final_val_loss), 6),
            "threshold": round(float(self.threshold), 6),
            "n_samples": X_normal.shape[0],
        }

    def _set_threshold(self, X_tensor: torch.Tensor):
        self.model.eval()
        with torch.no_grad():
            reconstructions = self.model(X_tensor.to(self.device))
            mse = torch.mean((X_tensor - reconstructions.cpu()) ** 2, dim=(1, 2))
            self.threshold = float(torch.quantile(mse, LSTM_THRESHOLD_PERCENTILE / 100.0))

    def predict(self, X: np.ndarray) -> tuple:
        if self.model is None:
            raise RuntimeError("LSTM model not loaded. Call load() or train() first.")

        self.model.eval()
        X_tensor = torch.FloatTensor(X).unsqueeze(1)

        with torch.no_grad():
            reconstructions = self.model(X_tensor.to(self.device))
            mse = torch.mean((X_tensor - reconstructions.cpu()) ** 2, dim=(1, 2)).numpy()

        anomaly_scores = np.clip(mse / (2 * self.threshold), 0.0, 1.0)
        predictions = (mse > self.threshold).astype(int)

        return anomaly_scores, predictions

    def save(self, path: str = None):
        if self.model is None:
            raise RuntimeError("No model to save.")

        model_path = path or os.path.join(MODEL_DIR, LSTM_MODEL_FILE)
        threshold_path = os.path.join(MODEL_DIR, LSTM_THRESHOLD_FILE)

        if model_path.endswith(".keras"):
            model_path = model_path.replace(".keras", ".pt")

        torch.save(self.model.state_dict(), model_path)
        joblib.dump(self.threshold, threshold_path)

        print(f"[LSTM] Model saved to {model_path}")
        print(f"[LSTM] Threshold saved to {threshold_path}")

    def load(self, path: str = None):
        model_path = path or os.path.join(MODEL_DIR, LSTM_MODEL_FILE)
        threshold_path = os.path.join(MODEL_DIR, LSTM_THRESHOLD_FILE)

        if model_path.endswith(".keras"):
            model_path = model_path.replace(".keras", ".pt")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"LSTM model not found at {model_path}. Run /train?model_type=lstm first.")

        self.model = _LSTMAutoencoderNet(self.n_features, LSTM_ENCODING_DIM).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        self.model.eval()
        self.threshold = joblib.load(threshold_path)

        print(f"[LSTM] Model loaded from {model_path}")
        print(f"[LSTM] Threshold: {self.threshold:.6f}")

    def is_trained(self) -> bool:
        return self.model is not None and self.threshold is not None
