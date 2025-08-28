# models/transformer_model.py

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler

class TransformerModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, nhead, num_layers):
        super(TransformerModel, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.embedding = nn.Linear(input_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(hidden_dim, output_dim)

        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

    def forward(self, x):
        x = self.embedding(x)
        x = x.permute(1, 0, 2)  # Transformer expects input shape (seq_len, batch_size, hidden_dim)
        x = self.transformer_encoder(x)
        x = x.permute(1, 0, 2)  # Back to (batch_size, seq_len, hidden_dim)
        x = self.fc(x[:, -1, :])  # Use the output of the last time step
        return x

    def fit(self, X, y, epochs, lr):
        # 将 X 和 y 转换为 NumPy 数组
        X_np = X.numpy()
        y_np = y.numpy()

        X_scaled = self.scaler_X.fit_transform(X_np)
        y_scaled = self.scaler_y.fit_transform(y_np.reshape(-1, 1)).ravel()

        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(1)  # 扩展为三维 (batch_size, seq_len=1, input_dim)
        y_tensor = torch.tensor(y_scaled, dtype=torch.float32).view(-1, 1)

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
            # 将 X 转换为 NumPy 数组
            X_np = X.numpy()
            X_scaled = self.scaler_X.transform(X_np)
            X_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(1)  # 扩展为三维 (batch_size, seq_len=1, input_dim)
            predictions_scaled = self(X_tensor).numpy()
            return torch.tensor(self.scaler_y.inverse_transform(predictions_scaled), dtype=torch.float32)
