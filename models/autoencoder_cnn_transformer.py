import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler

class AutoencoderCNNTransformer(nn.Module):
    def __init__(self, input_dim, cnn_channels, transformer_heads, transformer_layers):
        super(AutoencoderCNNTransformer, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=cnn_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )
        transformer_layer = nn.TransformerEncoderLayer(d_model=cnn_channels, nhead=transformer_heads)
        self.transformer = nn.TransformerEncoder(transformer_layer, num_layers=transformer_layers)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(in_channels=cnn_channels, out_channels=1, kernel_size=2, stride=2),
            nn.ReLU()
        )
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

    def forward(self, x):
        x = x.unsqueeze(1)  # Add channel dimension
        x = self.encoder(x)
        x = self.transformer(x.permute(2, 0, 1)).permute(1, 2, 0)  # Transform and permute back
        x = self.decoder(x)
        return x.squeeze(1)  # Remove channel dimension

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
