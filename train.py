import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
import joblib

# --- Configuration ---
ORIGINAL_DATA_PATH = "betterdataset.csv"
TIME_STEPS = 150
BATCH_SIZE = 64
NUM_EPOCHS = 20 # Train for a bit longer on augmented data
LEARNING_RATE = 0.001
TEST_SPLIT_RATIO = 0.2
RANDOM_STATE = 42

# --- Filenames for the NEW Robust Model ---
ROBUST_SCALER_FILENAME = "robust_scaler.joblib"
ROBUST_LABEL_ENCODER_FILENAME = "robust_label_encoder.joblib"
ROBUST_MODEL_WEIGHTS_FILENAME = "robust_model_weights.pth"

# --- 1. Data Augmentation Functions ---
# This is the core of the fix. These functions create messy data.
def add_noise(sequence, noise_level=0.05):
    """Adds random noise to the sequence."""
    noise = np.random.normal(0, noise_level, sequence.shape)
    return sequence + noise

def scale_sequence(sequence, min_scale=0.9, max_scale=1.1):
    """Scales the entire sequence by a random factor."""
    scaling_factor = np.random.uniform(min_scale, max_scale)
    return sequence * scaling_factor

def apply_augmentations(sequence):
    """Applies a random set of augmentations to a sequence."""
    seq = sequence.copy()
    seq = add_noise(seq)
    seq = scale_sequence(seq)
    return seq

# --- 2. Data Loading and Preparation ---
print("--- Step 1: Loading Original Data ---")
df = pd.read_csv(ORIGINAL_DATA_PATH)
features = df.iloc[:, 1:].values
labels = df.iloc[:, 0].values

label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(labels)
num_classes = len(np.unique(encoded_labels))

scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)
num_features = features_scaled.shape[1]

# --- 3. Create Original Sequences ---
print("--- Step 2: Creating Base Sequences ---")
def create_sequences(data, labels, time_steps):
    X, y = [], []
    for i in range(0, len(data) - time_steps, time_steps // 4):
        X.append(data[i : i + time_steps])
        counts = np.bincount(labels[i : i + time_steps])
        y.append(np.argmax(counts))
    return np.array(X), np.array(y)

X_orig, y_orig = create_sequences(features_scaled, encoded_labels, TIME_STEPS)
print(f"Created {len(X_orig)} original sequences.")

# --- 4. Apply Augmentation to Create a New, Larger Dataset ---
print("--- Step 3: Augmenting Data to Create a Robust Dataset ---")
X_augmented = []
y_augmented = []

# Keep the original sequences, and add augmented versions
for seq, label in zip(X_orig, y_orig):
    # Add the original sequence
    X_augmented.append(seq)
    y_augmented.append(label)
    
    # Add 2 augmented versions of the same sequence
    X_augmented.append(apply_augmentations(seq))
    y_augmented.append(label)
    X_augmented.append(apply_augmentations(seq))
    y_augmented.append(label)

X_augmented = np.array(X_augmented)
y_augmented = np.array(y_augmented)

print(f"New augmented dataset size: {len(X_augmented)} sequences.")

# --- 5. Data Splitting and DataLoader Creation ---
print("--- Step 4: Splitting Data ---")
X_tensor = torch.tensor(X_augmented, dtype=torch.float32)
y_tensor = torch.tensor(y_augmented, dtype=torch.long)

X_train, X_test, y_train, y_test = train_test_split(
    X_tensor, y_tensor, test_size=TEST_SPLIT_RATIO, random_state=RANDOM_STATE, stratify=y_tensor
)

train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
print("DataLoaders created.")

# --- 6. Model Definition (Identical to your prediction script) ---
class CNN_LSTM_Model(nn.Module):
    def __init__(self, input_features, num_classes):
        super(CNN_LSTM_Model, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=input_features, out_channels=64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.lstm = nn.LSTM(input_size=64, hidden_size=32, num_layers=2, batch_first=True, dropout=0.4) # Made LSTM more robust
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool1(x)
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)
        out = self.fc(lstm_out[:, -1, :])
        return out

# --- 7. Training the New Robust Model ---
print("--- Step 5: Training New Robust Model ---")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN_LSTM_Model(num_features, num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

best_test_accuracy = 0.0

for epoch in range(NUM_EPOCHS):
    model.train()
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

    # Evaluation
    model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for X_batch_test, y_batch_test in test_loader:
            X_batch_test, y_batch_test = X_batch_test.to(device), y_batch_test.to(device)
            outputs_test = model(X_batch_test)
            _, predicted_test = torch.max(outputs_test.data, 1)
            test_total += y_batch_test.size(0)
            test_correct += (predicted_test == y_batch_test).sum().item()
    
    test_accuracy = 100 * test_correct / test_total
    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}], Test Accuracy: {test_accuracy:.2f}%")

    if test_accuracy > best_test_accuracy:
        best_test_accuracy = test_accuracy
        # Save the new robust model weights
        torch.save(model.state_dict(), ROBUST_MODEL_WEIGHTS_FILENAME)

# --- 8. Save the Preprocessing Objects ---
# These are the same as before, but we save them with new names for clarity
joblib.dump(scaler, ROBUST_SCALER_FILENAME)
joblib.dump(label_encoder, ROBUST_LABEL_ENCODER_FILENAME)

print("\n--- Training Finished ---")
print(f"Best Test Accuracy on augmented data: {best_test_accuracy:.2f}%")
print(f"Model saved to '{ROBUST_MODEL_WEIGHTS_FILENAME}'")
print(f"Scaler saved to '{ROBUST_SCALER_FILENAME}'")
print(f"Label encoder saved to '{ROBUST_LABEL_ENCODER_FILENAME}'")