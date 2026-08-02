import numpy as np
import torch
import os
import sys
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend (doesn't require Tcl/Tk)
import matplotlib.pyplot as plt
from simple_benchmark import run_patchtst_benchmark
from features import prepare_multi_modal_data, create_sliding_windows
from model import BiLSTMForecaster
import io

# Suppress encoding warnings
import warnings
warnings.filterwarnings('ignore')


def plot_comparison(test_df, bilstm_preds, patchtst_preds):
    """
    Plot comparison between actual fatigue and model predictions.
    """
    plt.figure(figsize=(12, 6))
    
    # Plot actual fatigue
    plt.plot(test_df['y'].values, 'k--', label='Actual Fatigue', linewidth=2)
    
    # Plot BiLSTM predictions
    plt.plot(bilstm_preds, 'b-', label='BiLSTM', linewidth=2)
    
    # Plot PatchTST predictions
    plt.plot(patchtst_preds['PatchTST'].values, 'orange', label='PatchTST', linewidth=2)
    
    # Add legend, grid, title, and labels
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.title('BiLSTM vs. PatchTST Fatigue Forecasting', fontsize=14, fontweight='bold')
    plt.xlabel('Time Step', fontsize=12)
    plt.ylabel('Fatigue Score', fontsize=12)
    
    # Create results directory if it doesn't exist
    os.makedirs('results', exist_ok=True)
    
    # Save the figure
    plt.savefig('results/comparison_plot.png', dpi=300, bbox_inches='tight')
    plt.close()


def get_bilstm_predictions(participant_id):
    """
    Get BiLSTM predictions for a participant using Leave-One-Subject-Out framework.
    """
    # Define all participant IDs
    participant_ids = [f'p{i:02d}' for i in range(1, 17)]
    
    # Get training participants (all except the target participant)
    train_participants = [p for p in participant_ids if p != participant_id]
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load and prepare training data
    X_train_list = []
    y_train_list = []
    
    for participant in train_participants:
        try:
            # Suppress print output from features module
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            try:
                merged_df = prepare_multi_modal_data(participant)
            finally:
                sys.stdout = old_stdout
                
            if merged_df is not None and len(merged_df) > 7:
                # Suppress print output from sliding windows
                old_stdout = sys.stdout
                sys.stdout = io.StringIO()
                try:
                    X, y = create_sliding_windows(merged_df, window_size=7, 
                                                 feature_columns=['fatigue', 'overall_score'])
                finally:
                    sys.stdout = old_stdout
                    
                X_train_list.append(X)
                y_train_list.append(y)
        except Exception as e:
            pass  # Silently skip participants with errors
    
    if not X_train_list:
        raise ValueError("No valid training data available")
    
    # Concatenate training data
    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    
    # Load and prepare test data
    merged_df_test = prepare_multi_modal_data(participant_id)
    if merged_df_test is None or len(merged_df_test) <= 7:
        raise ValueError(f"Insufficient test data for {participant_id}")
    
    X_test, y_test = create_sliding_windows(merged_df_test, window_size=7,
                                           feature_columns=['fatigue', 'overall_score'])
    
    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train)
    X_test_tensor = torch.FloatTensor(X_test)
    
    # Initialize and train BiLSTM model
    model = BiLSTMForecaster(input_size=2, hidden_size=64, num_layers=2)
    model = model.to(device)
    
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Move tensors to device
    X_train_tensor = X_train_tensor.to(device)
    y_train_tensor = y_train_tensor.to(device)
    X_test_tensor = X_test_tensor.to(device)
    
    # Training loop
    print("  Training BiLSTM model...")
    for epoch in range(50):
        y_pred = model(X_train_tensor).squeeze()
        loss = criterion(y_pred, y_train_tensor)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1}/50, Loss: {loss.item():.6f}")
    
    # Generate predictions on test set
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_tensor).squeeze()
        bilstm_preds = y_pred.cpu().numpy()
    
    return bilstm_preds


def main():
    """
    Run benchmarking comparison between BiLSTM and PatchTST models.
    """
    # Set participant ID
    participant_id = 'p16'
    
    print("="*70)
    print(f"Running BiLSTM vs. PatchTST Benchmark for {participant_id.upper()}")
    print("="*70)
    
    # Get BiLSTM predictions
    print(f"\nGenerating BiLSTM predictions for {participant_id.upper()}...")
    bilstm_preds = get_bilstm_predictions(participant_id)
    print(f"BiLSTM predictions shape: {bilstm_preds.shape}")
    
    # Run PatchTST benchmark
    print(f"\nRunning PatchTST benchmark for {participant_id.upper()}...")
    test_df, patchtst_preds = run_patchtst_benchmark(participant_id)
    print(f"PatchTST predictions shape: {patchtst_preds.shape}")
    
    # Plot comparison
    print(f"\nGenerating comparison plot...")
    plot_comparison(test_df, bilstm_preds, patchtst_preds)
    
    print("="*70)
    print(f"✓ Benchmark complete for participant {participant_id.upper()}")
    print("✓ Comparison plot saved to results/comparison_plot.png")
    print("="*70)


if __name__ == '__main__':
    main()
