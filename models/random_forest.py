from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import torch

class RandomForestModel:
    def __init__(self, n_estimators=100, max_depth=None):
        self.model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth)
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

    def fit(self, X, y, epochs=None, lr=None):
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

        self.model.fit(X_scaled, y_scaled)

        # Calculate training loss
        y_pred = self.model.predict(X_scaled)
        mse = ((y_scaled - y_pred) ** 2).mean()
        print(f"Training MSE: {mse:.4f}")

        return []

    def predict(self, X):
        X_scaled = self.scaler_X.transform(X)
        predictions_scaled = self.model.predict(X_scaled)
        return torch.tensor(self.scaler_y.inverse_transform(predictions_scaled.reshape(-1, 1)).ravel(), dtype=torch.float32)
