import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler

class AutoencoderTransformerFCNN(nn.Module):
    def __init__(self, input_dim, encoding_dim, transformer_heads, transformer_layers, fcnn_hidden_dim):
        super(AutoencoderTransformerFCNN, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, encoding_dim),
            nn.ReLU()
        )
        transformer_layer = nn.TransformerEncoderLayer(d_model=encoding_dim, nhead=transformer_heads)
        self.transformer = nn.TransformerEncoder(transformer_layer, num_layers=transformer_layers)
        self.fcnn = nn.Sequential(
            nn.Linear(encoding_dim, fcnn_hidden_dim),
            nn.ReLU(),
            nn.Linear(fcnn_hidden_dim, 1)
        )
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

    def forward(self, x):
        x = self.encoder(x)
        x = self.transformer(x.unsqueeze(0)).squeeze(0)
        return self.fcnn(x)

    def fit(self, X, y, epochs, lr):
        X_scaled = self.scaler_X.fit_transform(X.cpu().numpy())
        y_scaled = self.scaler_y.fit_transform(y.cpu().numpy().reshape(-1, 1)).ravel()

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
            X_scaled = self.scaler_X.transform(X.cpu().numpy())
            X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
            predictions_scaled = self(X_tensor).cpu().numpy()
            return torch.tensor(self.scaler_y.inverse_transform(predictions_scaled), dtype=torch.float32)
