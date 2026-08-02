"""
Data Preprocessing Module for Fatigue Forecasting Project

This module provides functionality to clean and preprocess participant wellness data.
It handles data type conversions, sorting, and missing value imputation.
"""

import pandas as pd
from data_loader import load_participant_data


def clean_wellness_data(df):
    """
    Clean and preprocess wellness data for analysis.
    
    Args:
        df (pd.DataFrame): Raw wellness data from load_participant_data
    
    Returns:
        pd.DataFrame: Cleaned wellness data with proper data types and sorted by date
    
    Processing steps:
        1. Convert 'date' column to datetime format
        2. Sort data by date (ascending)
        3. Forward-fill missing values in 'fatigue' column
    
    Example:
        df_raw = load_participant_data('p01')
        df_clean = clean_wellness_data(df_raw)
        
    Note:
        To batch process all participants, extend with a loop:
        
        for pid in range(1, 17):  # p01-p16
            df_raw = load_participant_data(f'p{pid:02d}')
            if df_raw is not None:
                df_clean = clean_wellness_data(df_raw)
                # Save or process cleaned data
    """
    
    # Create a copy to avoid modifying the original DataFrame
    df = df.copy()
    
    # FIX: Rename the actual column to 'date'
    if 'effective_time_frame' in df.columns:
        df = df.rename(columns={'effective_time_frame': 'date'})
        print("✓ Renamed 'effective_time_frame' to 'date'")
    
    # Convert 'date' column to datetime format
    # This enables proper time-series analysis and sorting
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        print("✓ Converted 'date' column to datetime format")
    else:
        print("Warning: 'date' column not found in DataFrame")
    
    # Sort data by date in ascending order
    # This ensures chronological ordering for time-series analysis
    df = df.sort_values(by='date', na_position='last')
    print("✓ Sorted data by date")
    
    # Handle missing values in 'fatigue' column
    # Forward-fill (ffill) propagates the last known value forward
    if 'fatigue' in df.columns:
        missing_count = df['fatigue'].isna().sum()
        if missing_count > 0:
            df['fatigue'] = df['fatigue'].fillna(method='ffill')
            print(f"✓ Forward-filled {missing_count} missing values in 'fatigue' column")
        else:
            print("✓ No missing values in 'fatigue' column")
    else:
        print("Warning: 'fatigue' column not found in DataFrame")
    
    return df


def main():
    """
    Main execution block: Load, clean, and display sample wellness data for p01.
    
    This demonstrates the preprocessing pipeline and verifies data quality.
    """
    
    # Load raw wellness data for participant p01
    participant_id = 'p01'
    print(f"Loading data for {participant_id}...\n")
    df_raw = load_participant_data(participant_id)
    
    if df_raw is not None:
        # Clean the wellness data
        print("Cleaning data...\n")
        df_clean = clean_wellness_data(df_raw)
        
        # Display cleaned data
        print(f"\n--- First 5 Rows of Cleaned {participant_id} Data ---")
        print(df_clean.head())
        
        print(f"\n--- Data Info (Column Types and Non-Null Counts) ---")
        df_clean.info()
        
        print(f"\n--- Data Summary ---")
        print(f"Total rows: {len(df_clean)}")
        print(f"Date range: {df_clean['date'].min()} to {df_clean['date'].max()}")
    else:
        print(f"Failed to load data for {participant_id}")


if __name__ == '__main__':
    main()
