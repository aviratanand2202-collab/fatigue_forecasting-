"""
Training Module with Leave-One-Subject-Out (LOSO) Cross-Validation

This module trains the BiLSTMForecaster model using a Leave-One-Subject-Out (LOSO)
validation framework, which is standard practice in clinical and health research.

LOSO Validation:
- In each iteration, one participant is held out as the test set
- All other participants (15 out of 16) are combined into the training set
- This process repeats 16 times, once for each participant
- This provides unbiased evaluation and ensures the model generalizes across subjects

Reference: Common in clinical research to ensure inter-subject generalization
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')  # Set the backend to 'Agg' (Anti-Grain Geometry) for headless saving
import matplotlib.pyplot as plt
from model import BiLSTMForecaster
from features import prepare_multi_modal_data, create_sliding_windows


def train_model(model, X_train, y_train, epochs=50, learning_rate=0.001, device='cpu'):
    """
    Train the BiLSTMForecaster model on training data.
    
    Args:
        model (BiLSTMForecaster): The model to train
        X_train (torch.Tensor): Training input features (N, 7, 2)
        y_train (torch.Tensor): Training target values (N,)
        epochs (int): Number of training epochs
        learning_rate (float): Learning rate for Adam optimizer
        device (str): Device to train on ('cpu' or 'cuda')
    
    Returns:
        float: Final training loss
    """
    
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Move tensors to device
    X_train = X_train.to(device)
    y_train = y_train.to(device)
    
    # Training loop
    for epoch in range(epochs):
        # Forward pass
        y_pred = model(X_train).squeeze()
        loss = criterion(y_pred, y_train)
        
        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Print loss every 10 epochs
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{epochs}, Loss: {loss.item():.6f}")
    
    final_loss = loss.item()
    return final_loss


def evaluate_model(model, X_test, y_test, device='cpu'):
    """
    Evaluate the model on test data.
    
    Args:
        model (BiLSTMForecaster): The trained model
        X_test (torch.Tensor): Test input features (N, 7, 2)
        y_test (torch.Tensor): Test target values (N,)
        device (str): Device to evaluate on ('cpu' or 'cuda')
    
    Returns:
        float: Test loss (MSE)
    """
    
    model = model.to(device)
    model.eval()
    
    criterion = nn.MSELoss()
    
    # Move tensors to device
    X_test = X_test.to(device)
    y_test = y_test.to(device)
    
    with torch.no_grad():
        y_pred = model(X_test).squeeze()
        test_loss = criterion(y_pred, y_test)
    
    return test_loss.item()


def main():
    """
    Main execution: Leave-One-Subject-Out (LOSO) cross-validation training.
    
    This framework:
    1. Defines 16 participants (p01-p16)
    2. For each participant:
       - Holds that participant out as the test set
       - Trains on all other 15 participants
       - Evaluates on the held-out participant
    3. Reports test loss for each subject
    4. Computes and reports mean performance across all subjects
    """
    
    print("="*70)
    print("BiLSTM Fatigue Forecasting - Leave-One-Subject-Out (LOSO) Training")
    print("="*70)
    print("\nLOSO Validation Strategy:")
    print("- Standard practice in clinical/health research")
    print("- Each iteration holds out one participant as test set")
    print("- Trains on remaining 15 participants")
    print("- Ensures model generalizes across subjects")
    print("="*70 + "\n")
    
    # Define all participant IDs (p01 through p16)
    participant_ids = [f'p{i:02d}' for i in range(1, 17)]
    
    # Set device (use GPU if available, otherwise CPU)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Training device: {device}\n")
    
    # Storage for results
    test_losses = []
    
    # Leave-One-Subject-Out loop
    for test_idx, test_participant in enumerate(participant_ids):
        print(f"\n{'='*70}")
        print(f"Iteration {test_idx + 1}/16: Test Subject = {test_participant.upper()}")
        print(f"{'='*70}")
        
        # Get training participants (all except the held-out one)
        train_participants = [p for p in participant_ids if p != test_participant]
        print(f"Training subjects: {', '.join([p.upper() for p in train_participants])}\n")
        
        # Load and prepare training data
        X_train_list = []
        y_train_list = []
        
        print("Loading training data...")
        for participant in train_participants:
            try:
                merged_df = prepare_multi_modal_data(participant)
                if merged_df is not None and len(merged_df) > 7:
                    X, y = create_sliding_windows(merged_df, window_size=7, 
                                                 feature_columns=['fatigue', 'overall_score'])
                    X_train_list.append(X)
                    y_train_list.append(y)
            except Exception as e:
                print(f"  Warning: Could not process {participant}: {e}")
        
        if not X_train_list:
            print(f"Skipping iteration: No valid training data\n")
            continue
        
        # Concatenate all training data
        X_train = np.concatenate(X_train_list, axis=0)
        y_train = np.concatenate(y_train_list, axis=0)
        print(f"Training data shape: X={X_train.shape}, y={y_train.shape}\n")
        
        # Load and prepare test data
        print(f"Loading test data for {test_participant.upper()}...")
        try:
            merged_df_test = prepare_multi_modal_data(test_participant)
            if merged_df_test is None or len(merged_df_test) <= 7:
                print(f"Skipping iteration: Insufficient test data for {test_participant}\n")
                continue
            
            X_test, y_test = create_sliding_windows(merged_df_test, window_size=7,
                                                   feature_columns=['fatigue', 'overall_score'])
            print(f"Test data shape: X={X_test.shape}, y={y_test.shape}\n")
        except Exception as e:
            print(f"Skipping iteration: Could not process test data: {e}\n")
            continue
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train)
        X_test_tensor = torch.FloatTensor(X_test)
        y_test_tensor = torch.FloatTensor(y_test)
        
        # Initialize fresh model for this iteration
        # This ensures each fold gets an untrained model
        model = BiLSTMForecaster(input_size=2, hidden_size=64, num_layers=2)
        print(f"\nInitialized fresh BiLSTMForecaster model")
        
        # Train the model
        print(f"\nTraining for 50 epochs...")
        train_loss = train_model(model, X_train_tensor, y_train_tensor, 
                                epochs=50, learning_rate=0.001, device=device)
        print(f"Final training loss: {train_loss:.6f}")
        
        # Evaluate on test set
        print(f"\nEvaluating on {test_participant.upper()} test set...")
        test_loss = evaluate_model(model, X_test_tensor, y_test_tensor, device=device)
        test_losses.append(test_loss)
        
        print(f"\n✓ Test MSE for {test_participant.upper()}: {test_loss:.6f}\n")
        
        # Visualization for the last subject (p16)
        if test_participant == 'p16':
            print(f"\nGenerating prediction visualization for {test_participant.upper()}...")
            
            # Create results directory if it doesn't exist
            os.makedirs('results', exist_ok=True)
            
            # Get predictions on test set
            model.eval()
            with torch.no_grad():
                y_pred_tensor = model(X_test_tensor.to(device)).squeeze().cpu().numpy()
            
            y_actual = y_test_tensor.cpu().numpy()
            
            # Create visualization
            plt.figure(figsize=(12, 6))
            plt.plot(y_actual, label='Actual Fatigue', marker='o', linewidth=2, markersize=6, alpha=0.8)
            plt.plot(y_pred_tensor, label='Predicted Fatigue', marker='s', linewidth=2, markersize=6, alpha=0.8)
            plt.xlabel('Time Step (Days)', fontsize=12)
            plt.ylabel('Fatigue Score', fontsize=12)
            plt.title(f'Actual vs. Predicted Fatigue - {test_participant.upper()} (Test Subject)', fontsize=14, fontweight='bold')
            plt.legend(fontsize=11)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            # Save plot
            plot_path = os.path.join('results', 'p16_prediction.png')
            plt.savefig(plot_path, dpi=300)
            print(f"✓ Plot saved to {plot_path}")
            plt.close()
    
    # Summary statistics
    print("\n" + "="*70)
    print("LOSO Cross-Validation Summary")
    print("="*70)
    
    if test_losses:
        mean_mse = np.mean(test_losses)
        std_mse = np.std(test_losses)
        min_mse = np.min(test_losses)
        max_mse = np.max(test_losses)
        
        print(f"\nTest MSE per subject:")
        for i, participant in enumerate(participant_ids):
            if i < len(test_losses):
                print(f"  {participant.upper()}: {test_losses[i]:.6f}")
        
        print(f"\nOverall Performance Metrics:")
        print(f"  Mean Squared Error (MSE): {mean_mse:.6f}")
        print(f"  Standard Deviation: {std_mse:.6f}")
        print(f"  Min MSE: {min_mse:.6f}")
        print(f"  Max MSE: {max_mse:.6f}")
        print(f"\nAverage RMSE: {np.sqrt(mean_mse):.6f}")
        print("="*70)
    else:
        print("No valid results to report.")


if __name__ == '__main__':
    main()
