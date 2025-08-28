import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler

class CNNFCNN(nn.Module):
    def __init__(self, input_dim, cnn_channels, fcnn_hidden_dim):
        super(CNNFCNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=cnn_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )
        self.fcnn = nn.Sequential(
            nn.Linear(cnn_channels * (input_dim // 2), fcnn_hidden_dim),
            nn.ReLU(),
            nn.Linear(fcnn_hidden_dim, 1)
        )
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

    def forward(self, x):
        x = x.unsqueeze(1)  # Add channel dimension
        x = self.cnn(x)
        x = x.view(x.size(0), -1)  # Flatten
        return self.fcnn(x)

    def fit(self, X, y, epochs, lr):
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        y_tensor = torch.tensor(y_scaled, dtype=torch.float32)

        optimizer = optim.Adam(self.parameters(), lr=lr)
        criterion = nn.MSELoss()
        loss_values = []

        for epoch in range(epochs):
            self.train()
            optimizer.zero_grad()
            outputs = self(X_tensor)
            loss = criterion(outputs, y_tensor)
            loss.backward()
            optimizer.step()

            loss_values.append(loss.item())
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}")

        return loss_values

    def predict(self, X):
        self.eval()
        with torch.no_grad():
            X_scaled = self.scaler_X.transform(X)
            X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
            predictions_scaled = self(X_tensor).cpu().numpy()
            return torch.tensor(self.scaler_y.inverse_transform(predictions_scaled), dtype=torch.float32)
