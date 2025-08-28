import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler

class AutoencoderCNNLSTM(nn.Module):
    def __init__(self, input_dim, encoding_dim, cnn_channels, lstm_hidden_dim, lstm_layers):
        super(AutoencoderCNNLSTM, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=cnn_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )
        self.lstm = nn.LSTM(input_size=cnn_channels, hidden_size=lstm_hidden_dim, num_layers=lstm_layers, batch_first=True)
        self.decoder = nn.Sequential(
            nn.Linear(lstm_hidden_dim, encoding_dim),
            nn.ReLU(),
            nn.Linear(encoding_dim, input_dim)
        )
        self.output = nn.Linear(input_dim, 1)
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

    def forward(self, x):
        x = x.unsqueeze(1)  # Add channel dimension
        x = self.encoder(x)
        x = x.permute(0, 2, 1)  # Swap channel and sequence dimensions
        x, _ = self.lstm(x)
        x = self.decoder(x[:, -1, :])  # Use the last output of LSTM
        return self.output(x)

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
