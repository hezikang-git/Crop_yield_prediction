import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler

class CNNLSTMAttention(nn.Module):
    def __init__(self, input_dim, cnn_channels, lstm_hidden_dim, lstm_layers, attention_dim):
        super(CNNLSTMAttention, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=cnn_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )
        self.lstm = nn.LSTM(input_size=cnn_channels, hidden_size=lstm_hidden_dim, num_layers=lstm_layers, batch_first=True)
        self.attention = nn.Linear(lstm_hidden_dim, attention_dim)
        self.decoder = nn.Sequential(
            nn.Linear(attention_dim, input_dim),
            nn.ReLU()
        )
        self.output = nn.Linear(input_dim, 1)
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

    def forward(self, x):
        x = x.unsqueeze(1)  # Add channel dimension
        x = self.encoder(x)
        x = x.permute(0, 2, 1)  # Swap channel and sequence dimensions
        lstm_out, _ = self.lstm(x)
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context_vector = torch.sum(attention_weights * lstm_out, dim=1)
        x = self.decoder(context_vector)
        return self.output(x)

    def fit(self, X, y, epochs, lr, device='cuda'):
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(device)
        y_tensor = torch.tensor(y_scaled, dtype=torch.float32).to(device)

        self.to(device)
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

    def predict(self, X, device='cuda'):
        self.eval()
        with torch.no_grad():
            X_scaled = self.scaler_X.transform(X)
            X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(device)
            predictions_scaled = self(X_tensor).cpu().numpy()  # Move tensor to CPU before converting to NumPy
            predictions = self.scaler_y.inverse_transform(predictions_scaled)
            return predictions
