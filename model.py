import torch
import torch.nn as nn

class CNN_LSTM_Model(nn.Module):
    """
    Defines the CNN-LSTM model architecture for activity recognition.
    - 1D Convolutional layer to extract spatial features from sequence data.
    - LSTM layers to learn temporal dependencies.
    - A final fully connected layer for classification.
    """
    def __init__(self, input_features, num_classes):
        super(CNN_LSTM_Model, self).__init__()
        # Convolutional Block
        self.conv1 = nn.Conv1d(in_channels=input_features, out_channels=64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        
        # LSTM Block
        self.lstm = nn.LSTM(input_size=64, hidden_size=32, num_layers=2, batch_first=True, dropout=0.4)
        
        # Classifier
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        # The input x is expected to be of shape (batch_size, sequence_length, features)
        
        # Reshape for Conv1D: (batch_size, features, sequence_length)
        x = x.permute(0, 2, 1)
        
        # Pass through convolutional block
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool1(x)
        
        # Reshape for LSTM: (batch_size, new_sequence_length, conv_out_channels)
        x = x.permute(0, 2, 1)
        
        # Pass through LSTM
        # We only need the output of the last time step for classification
        lstm_out, _ = self.lstm(x)
        last_time_step_out = lstm_out[:, -1, :]
        
        # Pass through the final classifier
        out = self.fc(last_time_step_out)
        
        return out