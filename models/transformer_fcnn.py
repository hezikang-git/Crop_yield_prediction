import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler


class TransformerFCNN(nn.Module):
    def __init__(self, input_dim, transformer_heads, transformer_layers, fcnn_hidden_dim):
        super(TransformerFCNN, self).__init__()

        # 确保 input_dim 可以被 transformer_heads 整除
        assert input_dim % transformer_heads == 0, "input_dim must be divisible by transformer_heads"

        # Transformer expects the input to have shape (seq_len, batch, features)
        self.transformer = nn.Transformer(d_model=input_dim, nhead=transformer_heads,
                                          num_encoder_layers=transformer_layers)

        self.fcnn = nn.Sequential(
            nn.Linear(input_dim, fcnn_hidden_dim),
            nn.ReLU(),
            nn.Linear(fcnn_hidden_dim, 1)
        )

        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        # We need to permute it to (seq_len, batch_size, input_dim) for the transformer
        x = x.permute(1, 0, 2)  # Change shape to (seq_len, batch_size, input_dim)
        x = self.transformer(x)  # Pass through transformer
        x = x.mean(dim=0)  # Average over the sequence length dimension
        return self.fcnn(x)  # Pass through FCNN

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
            outputs = self(X_tensor.unsqueeze(1))  # Add sequence dimension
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
            predictions_scaled = self(X_tensor.unsqueeze(1)).cpu().numpy()  # Add sequence dimension
            return torch.tensor(self.scaler_y.inverse_transform(predictions_scaled), dtype=torch.float32)
