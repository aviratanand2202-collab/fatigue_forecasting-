"""
BiLSTM Model for Fatigue Forecasting

This module defines a bidirectional LSTM neural network for time-series
fatigue prediction based on multi-modal wellness and sleep data.
"""

import torch
import torch.nn as nn


class BiLSTMForecaster(nn.Module):
    """
    Bidirectional LSTM model for fatigue forecasting.
    
    This model processes multi-modal time-series data (fatigue and sleep_score)
    using a bidirectional LSTM followed by a fully connected layer to predict
    the next day's fatigue score.
    
    Architecture:
        Input (batch, window_size, input_size)
            ↓
        BiLSTM layers (bidirectional, processes sequence in both directions)
            ↓
        Extract last time step output
            ↓
        Linear layer (fully connected)
            ↓
        Output (batch, 1) - single fatigue prediction
    """
    
    def __init__(self, input_size=2, hidden_size=64, num_layers=2):
        """
        Initialize the BiLSTMForecaster model.
        
        Args:
            input_size (int): Number of input features (default: 2 for fatigue + sleep_score)
            hidden_size (int): Number of hidden units in LSTM (default: 64)
            num_layers (int): Number of stacked LSTM layers (default: 2)
        """
        super(BiLSTMForecaster, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Bidirectional LSTM layer
        # With bidirectional=True, the output size will be 2 * hidden_size
        # batch_first=True means input/output tensors are (batch, seq, features)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0  # Regularization between layers
        )
        
        # Fully connected layer
        # Input: 2 * hidden_size (due to bidirectional concatenation)
        # Output: 1 (single fatigue prediction)
        self.fc = nn.Linear(in_features=2 * hidden_size, out_features=1)
        
        print(f"BiLSTMForecaster initialized:")
        print(f"  Input size: {input_size}")
        print(f"  Hidden size: {hidden_size}")
        print(f"  LSTM layers: {num_layers}")
        print(f"  BiLSTM output size: {2 * hidden_size} (2 * {hidden_size})")
    
    def forward(self, x):
        """
        Forward pass through the model.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, window_size, input_size)
        
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, 1)
        
        Process:
            1. Pass input through BiLSTM to get sequence of outputs
            2. Extract the output from the last time step
            3. Pass through fully connected layer to get final prediction
        """
        
        # Pass input through BiLSTM
        # lstm_out shape: (batch_size, window_size, 2 * hidden_size)
        # hidden/cell states are not needed for this task
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Extract the output from the last time step
        # This is the most recent time step in the sequence
        # Shape: (batch_size, 2 * hidden_size)
        last_step_output = lstm_out[:, -1, :]
        
        # Pass through fully connected layer
        # Output shape: (batch_size, 1)
        prediction = self.fc(last_step_output)
        
        return prediction


def main():
    """
    Main execution block: Initialize model and test with dummy data.
    
    This demonstrates the BiLSTMForecaster architecture and verifies
    that the model produces correctly shaped outputs.
    """
    
    print("="*70)
    print("BiLSTM Forecaster Model Test")
    print("="*70 + "\n")
    
    # Initialize model
    model = BiLSTMForecaster(input_size=2, hidden_size=64, num_layers=2)
    
    # Create dummy input tensor
    # Shape: (batch_size, window_size, features) = (32, 7, 2)
    # Represents: 32 samples, 7-day windows, 2 features (fatigue + sleep_score)
    batch_size = 32
    window_size = 7
    input_size = 2
    
    print(f"\nCreating dummy input tensor...")
    print(f"  Shape: ({batch_size}, {window_size}, {input_size})")
    print(f"  Interpretation: {batch_size} samples, {window_size}-day windows, {input_size} features")
    
    dummy_input = torch.randn(batch_size, window_size, input_size)
    print(f"  Input tensor shape: {dummy_input.shape}\n")
    
    # Forward pass through model
    print(f"Passing through BiLSTM model...")
    output = model(dummy_input)
    
    # Verify output shape
    print(f"\n--- Model Output ---")
    print(f"Output shape: {output.shape}")
    print(f"Expected shape: ({batch_size}, 1)")
    
    if output.shape == (batch_size, 1):
        print(f"✓ Output shape is correct!")
    else:
        print(f"✗ Output shape is incorrect!")
    
    # Display sample predictions
    print(f"\n--- Sample Predictions (first 5) ---")
    print(output[:5].detach().numpy())
    
    # Model parameter count
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n--- Model Parameters ---")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")


if __name__ == '__main__':
    main()
