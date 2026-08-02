import os
import pandas as pd
import matplotlib.pyplot as plt
from features import prepare_multi_modal_data
from data_adapter import convert_to_long_format
from neuralforecast.models import PatchTST
from neuralforecast import NeuralForecast


def run_patchtst_benchmark(participant_id):
    """
    Run PatchTST benchmark for fatigue forecasting.
    
    Parameters:
    -----------
    participant_id : str or int
        Identifier for the participant
    
    Returns:
    --------
    pd.DataFrame
        Forecast for the test set
    """
    # Load the data
    merged_df = prepare_multi_modal_data(participant_id)
    
    # Convert to long format
    long_df = convert_to_long_format(merged_df, participant_id)
    
    # Split into train (80%) and test (20%)
    split_idx = int(len(long_df) * 0.8)
    train_df = long_df.iloc[:split_idx].copy()
    test_df = long_df.iloc[split_idx:].copy()
    
    # Initialize PatchTST model
    model = PatchTST(
        h=1,
        input_size=7,
        patch_len=4,
        encoder_layers=2,
        n_heads=4,
        hidden_size=64,
        max_steps=50
    )
    
    # Initialize NeuralForecast
    nf = NeuralForecast(
        models=[model],
        freq='D'
    )
    
    # Fit the model
    nf.fit(df=train_df)
    
    # Generate forecast for test set
    forecast = nf.predict(df=test_df)
    
    return test_df, forecast


def plot_comparison(test_df, bilstm_preds, patchtst_preds):
    """
    Plot comparison between actual fatigue and model predictions.
    
    Parameters:
    -----------
    test_df : pd.DataFrame
        Ground truth DataFrame with 'y' column
    bilstm_preds : array-like
        BiLSTM predictions
    patchtst_preds : pd.DataFrame
        PatchTST predictions from NeuralForecast (should have 'PatchTST' column)
    """
    # Create figure and axis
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
