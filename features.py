"""
Feature Engineering Module for Fatigue Forecasting Project

This module provides functionality to transform time-series wellness data
into supervised learning samples using sliding windows.
"""

import numpy as np
import pandas as pd
from data_loader import load_participant_data, load_sleep_data
from preprocess import clean_wellness_data


def prepare_multi_modal_data(participant_id):
    """
    Load and merge wellness and sleep data for a participant.
    
    This function combines wellness metrics (fatigue) and sleep data into a single
    time-indexed DataFrame for multi-modal feature engineering.
    
    Args:
        participant_id (str): Participant identifier (e.g., 'p01')
    
    Returns:
        pd.DataFrame: Merged wellness and sleep data with features ['date', 'fatigue', 'overall_score']
                     or None if either dataset cannot be loaded
    
    Example:
        merged_df = prepare_multi_modal_data('p01')
        X, y = create_sliding_windows(merged_df, window_size=7)
        # X.shape will be (n_samples, 7, 2) - 2 features (fatigue, overall_score)
        
    Note:
        To batch process all participants with multi-modal data:
        
        X_all, y_all = [], []
        for pid in range(1, 17):  # p01-p16
            merged_df = prepare_multi_modal_data(f'p{pid:02d}')
            if merged_df is not None:
                X, y = create_sliding_windows(merged_df, window_size=7)
                X_all.append(X)
                y_all.append(y)
        
        X_combined = np.concatenate(X_all, axis=0)
        y_combined = np.concatenate(y_all)
    """
    
    print(f"\nLoading multi-modal data for {participant_id}...")
    
    # Load and clean wellness data
    wellness_df = load_participant_data(participant_id)
    if wellness_df is None:
        print(f"Error: Could not load wellness data for {participant_id}")
        return None
    
    wellness_df = clean_wellness_data(wellness_df)
    
    # Load and clean sleep data
    sleep_df = load_sleep_data(participant_id)
    if sleep_df is None:
        print(f"Error: Could not load sleep data for {participant_id}")
        return None
    
    sleep_df = sleep_df.copy()
    
    # Rename timestamp column to 'date' for consistent merging
    # Find the timestamp column (common names: 'date', 'dateTime', 'timestamp', etc.)
    timestamp_columns = [col for col in sleep_df.columns if col.lower() in ['date', 'datetime', 'timestamp']]
    
    if timestamp_columns:
        actual_col = timestamp_columns[0]
        if actual_col != 'date':
            sleep_df = sleep_df.rename(columns={actual_col: 'date'})
            print(f"✓ Renamed column '{actual_col}' to 'date' in sleep data")
    
    # Print sleep_df columns after renaming to confirm 'date' column exists
    print(f"Sleep data columns after processing: {sleep_df.columns.tolist()}")
    
    # Convert 'date' column to datetime format
    if 'date' in sleep_df.columns:
        sleep_df['date'] = pd.to_datetime(sleep_df['date'], errors='coerce')
    
    # Normalize dates by stripping time information (hours/minutes/seconds)
    # This ensures matching even if logs were taken at different times of day
    wellness_df['date'] = wellness_df['date'].dt.normalize()
    sleep_df['date'] = sleep_df['date'].dt.normalize()
    print("✓ Normalized dates (stripped time information for both datasets)")
    
    sleep_df = sleep_df.sort_values(by='date', na_position='last')
    
    # Merge on date column using inner join
    # This ensures we only have rows where both wellness and sleep data exist
    merged_df = pd.merge(wellness_df, sleep_df, on='date', how='inner')
    print(f"✓ Merged data: {len(merged_df)} rows after inner join on 'date'")
    
    return merged_df


def create_sliding_windows(df, window_size=7, feature_columns=None):
    """
    Transform time-series data into supervised learning samples using sliding windows.
    
    This function creates input-output pairs (X, y) where:
    - X: A 3D array of shape (n_samples, window_size, n_features) containing sequences of features
    - y: The 'fatigue' score for the next day (prediction target)
    
    Args:
        df (pd.DataFrame): Cleaned wellness data (must contain 'fatigue' column and specified features)
        window_size (int): Number of days to use as input features (default: 7)
        feature_columns (list): List of feature column names to include in X.
                               If None, uses ['fatigue', 'overall_score'] for multi-modal data
    
    Returns:
        tuple: (X, y) where:
            - X (np.ndarray): Shape (n_samples, window_size, n_features) - 3D input features
            - y (np.ndarray): Shape (n_samples,) - target values (fatigue for next day)
    
    Processing Notes:
        - Date normalization is applied to strip time information before merge
        - Default features are ['fatigue', 'overall_score'] for multi-modal analysis
    
    Example:
        # Single feature (1D windows)
        df_clean = clean_wellness_data(load_participant_data('p01'))
        X, y = create_sliding_windows(df_clean, window_size=7, feature_columns=['fatigue'])
        # X.shape = (n_samples, 7, 1)
        
        # Multi-modal (2+ features)
        merged_df = prepare_multi_modal_data('p01')
        X, y = create_sliding_windows(merged_df, window_size=7, feature_columns=['fatigue', 'overall_score'])
        # X.shape = (n_samples, 7, 2)
    """
    
    # Set default features if not provided (multi-modal by default)
    if feature_columns is None:
        feature_columns = ['fatigue', 'overall_score']
    
    # Validate that all required columns exist
    for col in feature_columns + ['fatigue']:
        if col not in df.columns:
            raise ValueError(f"DataFrame must contain '{col}' column")
    
    # Extract feature values as 2D numpy array (n_samples, n_features)
    feature_values = df[feature_columns].values
    fatigue_values = df['fatigue'].values
    n_samples = len(feature_values)
    n_features = len(feature_columns)
    
    # Validate window size
    if window_size >= n_samples:
        raise ValueError(
            f"window_size ({window_size}) must be smaller than dataset length ({n_samples})"
        )
    
    # Calculate the number of windows we can create
    n_windows = n_samples - window_size
    
    print(f"Creating sliding windows: {n_windows} windows from {n_samples} data points")
    print(f"Each window contains {window_size} days of {n_features} features, predicting 1 day ahead")
    
    # Initialize 3D array to store windows (n_windows, window_size, n_features)
    X = np.zeros((n_windows, window_size, n_features))
    y = np.zeros(n_windows)
    
    # Create sliding windows
    for i in range(n_windows):
        # X[i] contains all features from day i to day i+window_size-1
        X[i] = feature_values[i:i + window_size]
        # y[i] contains the fatigue value for day i+window_size (next day after the window)
        y[i] = fatigue_values[i + window_size]
    
    print(f"✓ Successfully created {n_windows} sliding windows with shape {X.shape}")
    
    return X, y


def main():
    """
    Main execution block: Load, merge, and create multi-modal sliding windows for p01.
    
    This demonstrates the multi-modal feature engineering pipeline combining
    wellness and sleep data into 3D feature tensors for time-series forecasting.
    """
    
    # Prepare multi-modal data (merged wellness + sleep)
    participant_id = 'p01'
    merged_df = prepare_multi_modal_data(participant_id)
    
    if merged_df is not None:
        # Display merged data info
        print(f"\n--- Merged Data Info ---")
        print(f"Total rows: {len(merged_df)}")
        print(f"Columns: {list(merged_df.columns)}")
        print(f"\nFirst 5 rows of merged data:")
        print(merged_df.head())
        
        # Create sliding windows for multi-modal data
        print("\n" + "="*60)
        print("Creating sliding windows for multi-modal feature engineering...")
        print("="*60)
        window_size = 7
        feature_cols = ['fatigue', 'overall_score']
        X, y = create_sliding_windows(merged_df, window_size=window_size, 
                                      feature_columns=feature_cols)
        
        # Display results
        print(f"\n--- Multi-Modal Sliding Window Transformation Results ---")
        print(f"Input features (X) shape: {X.shape}")
        print(f"  - {X.shape[0]} samples (windows)")
        print(f"  - {X.shape[1]} timesteps per sample ({window_size} days)")
        print(f"  - {X.shape[2]} features per timestep (fatigue, overall_score)")
        
        print(f"\nTarget values (y) shape: {y.shape}")
        print(f"  - {y.shape[0]} samples (predictions)")
        
        print(f"\n--- First Window Structure ---")
        if len(X) > 0:
            print(f"X[0] (first window):\n{X[0]}")
            print(f"\ny[0] (target for first window): {y[0]}")
        
        print(f"\n--- Data Summary ---")
        print(f"X min: {X.min():.2f}, max: {X.max():.2f}, mean: {X.mean():.2f}")
        print(f"y min: {y.min():.2f}, max: {y.max():.2f}, mean: {y.mean():.2f}")
    else:
        print(f"Failed to load multi-modal data for {participant_id}")


if __name__ == '__main__':
    main()
