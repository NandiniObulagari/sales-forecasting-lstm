import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split
import joblib

# -------------------------
# STEP 1: Load Data
# -------------------------
print("Loading data...")
X = np.load("X.npy")  # shape: (samples, timesteps, features)
y = np.load("y.npy")  # shape: (samples,)

print("X shape:", X.shape)
print("y shape:", y.shape)

# Convert to PyTorch tensors
X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)

# -------------------------
# STEP 2: Dataset & Dataloaders
# -------------------------
dataset = TensorDataset(X_tensor, y_tensor)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

# -------------------------
# STEP 3: Define LSTM Model
# -------------------------
class SalesLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super(SalesLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])  # take last timestep
        return out

input_size = X.shape[2]  # number of features
model = SalesLSTM(input_size=input_size)

# -------------------------
# STEP 4: Loss & Optimizer
# -------------------------
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# -------------------------
# STEP 5: Training Loop
# -------------------------
EPOCHS = 10
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

print("Training started...")
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            val_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS}, "
          f"Train Loss: {train_loss/len(train_loader):.4f}, "
          f"Val Loss: {val_loss/len(val_loader):.4f}")

# -------------------------
# STEP 6: Save Model
# -------------------------
torch.save(model.state_dict(), "sales_lstm.pth")
print("✅ Training complete. Model saved as 'sales_lstm.pth'.")
