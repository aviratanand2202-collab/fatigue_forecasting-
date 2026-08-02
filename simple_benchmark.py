import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from features import prepare_multi_modal_data
from data_adapter import convert_to_long_format


class SimplePatchTST(nn.Module):
    """
    Simplified PatchTST model for time series forecasting.
    Based on the PatchTST architecture but implemented with vanilla PyTorch.
    """
    def __init__(self, input_size=7, patch_len=4, hidden_size=64, 
                 n_heads=4, encoder_layers=2):
        super(SimplePatchTST, self).__init__()
        self.input_size = input_size
        self.patch_len = patch_len
        # Ensure num_patches divides evenly, or adjust patch_len
        self.num_patches = max(1, input_size // patch_len)
        
        # Patch embedding
        self.patch_embedding = nn.Linear(patch_len, hidden_size)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=min(n_heads, hidden_size),  # n_heads must not exceed hidden_size
            dim_feedforward=hidden_size * 4,
            batch_first=True,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=encoder_layers)
        
        # Output projection
        self.output_projection = nn.Linear(hidden_size * self.num_patches, 1)
        
    def forward(self, x):
        # x shape: (batch_size, input_size)
        batch_size = x.shape[0]
        
        # Reshape into patches
        # Pad if necessary to make input_size divisible by patch_len
        padded_size = self.num_patches * self.patch_len
        if x.shape[1] < padded_size:
            x = torch.nn.functional.pad(x, (0, padded_size - x.shape[1]))
        
        x = x[:, :padded_size].view(batch_size, self.num_patches, self.patch_len)
        
        # Embed patches
        x = self.patch_embedding(x)  # (batch_size, num_patches, hidden_size)
        
        # Apply transformer
        x = self.transformer(x)  # (batch_size, num_patches, hidden_size)
        
        # Flatten and project to output
        x = x.reshape(batch_size, -1)
        x = self.output_projection(x)  # (batch_size, 1)
        
        return x


def run_patchtst_benchmark(participant_id):
    """
    Run PatchTST benchmark for fatigue forecasting.
    
    Parameters:
    -----------
    participant_id : str or int
        Identifier for the participant
    
    Returns:
    --------
    tuple: (test_df, predictions)
        test_df: DataFrame with test data
        predictions: DataFrame with model predictions
    """
    # Load and convert data
    merged_df = prepare_multi_modal_data(participant_id)
    long_df = convert_to_long_format(merged_df, participant_id)
    
    # Split into train (80%) and test (20%)
    split_idx = int(len(long_df) * 0.8)
    train_df = long_df.iloc[:split_idx].copy()
    test_df = long_df.iloc[split_idx:].copy()
    
    # Prepare data for model
    # Create sequences of length 7 for input
    def create_sequences(data, seq_len=7):
        X, y = [], []
        for i in range(len(data) - seq_len):
            X.append(data[i:i+seq_len])
            y.append(data[i+seq_len])
        return np.array(X), np.array(y)
    
    X_train, y_train = create_sequences(train_df['y'].values, seq_len=7)
    X_test, y_test = create_sequences(test_df['y'].values, seq_len=7)
    
    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Insufficient data for training")
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train)
    X_test_tensor = torch.FloatTensor(X_test)
    
    # Initialize and train model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SimplePatchTST(input_size=7, patch_len=4, hidden_size=64, 
                          n_heads=4, encoder_layers=2)
    model = model.to(device)
    
    criterion = nn.MSELoss()
    # Use AdamW optimizer (better for Transformers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20, 
        min_lr=1e-6
    )
    
    # Training loop
    X_train_tensor = X_train_tensor.to(device)
    y_train_tensor = y_train_tensor.to(device)
    X_test_tensor = X_test_tensor.to(device)
    
    # Early stopping parameters
    best_loss = float('inf')
    patience = 50
    patience_counter = 0
    
    print("  Training PatchTST model...")
    for epoch in range(300):
        model.train()
        y_pred = model(X_train_tensor).squeeze()
        loss = criterion(y_pred, y_train_tensor)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update learning rate scheduler
        scheduler.step(loss)
        
        # Early stopping logic
        if loss.item() < best_loss:
            best_loss = loss.item()
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Print progress every 30 epochs
        if (epoch + 1) % 30 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"    Epoch {epoch+1}/300, Loss: {loss.item():.6f}, LR: {current_lr:.6f}")
        
        # Early stopping if patience exceeded
        if patience_counter >= patience:
            print(f"    Early stopping at epoch {epoch+1}. Best loss: {best_loss:.6f}")
            break
    
    # Generate predictions
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_tensor).squeeze()
        predictions = y_pred.cpu().numpy()
    
    # Create predictions dataframe to match expected format
    preds_df = pd.DataFrame({
        'PatchTST': predictions
    })
    
    # Return test_df with matching length
    test_df_matched = test_df.iloc[7:7+len(predictions)].reset_index(drop=True)
    
    return test_df_matched, preds_df
