"""
Data Loader Module for Fatigue Forecasting Project

This module provides functionality to load and clean participant data
from the PMData dataset structure.
"""

import os
import pandas as pd


def load_participant_data(participant_id):
    """
    Load and return cleaned wellness data for a specific participant.
    
    Args:
        participant_id (str): Participant identifier (e.g., 'p01', 'p02')
    
    Returns:
        pd.DataFrame: Cleaned wellness data for the participant, or None if file not found
    
    Example:
        df = load_participant_data('p01')
        
    Note:
        To extend this to multiple participants, wrap this function in a loop:
        
        for pid in ['p01', 'p02', 'p03', ...]:  # or use range(1, 17) for p01-p16
            df = load_participant_data(f'p{pid:02d}')
            if df is not None:
                # Process participant data
    """
    
    # Construct the path to the wellness.csv file
    # Directory structure: data/raw/PMdata/osfstorage-archive/pmdata/{participant_id}/pmsys/
    base_path = os.path.join(
        'data', 'raw', 'PMdata', 'osfstorage-archive', 'pmdata',
        participant_id, 'pmsys', 'wellness.csv'
    )
    
    # Check if the file exists before attempting to load
    if not os.path.exists(base_path):
        print(f"Warning: File not found for {participant_id} at {base_path}")
        return None
    
    # Load the CSV file
    try:
        df = pd.read_csv(base_path)
        print(f"Successfully loaded wellness data for {participant_id}")
        return df
    except Exception as e:
        print(f"Error loading data for {participant_id}: {e}")
        return None


def load_sleep_data(participant_id):
    """
    Load and return sleep data for a specific participant.
    
    Args:
        participant_id (str): Participant identifier (e.g., 'p01', 'p02')
    
    Returns:
        pd.DataFrame: Sleep data for the participant, or None if file not found
    
    Example:
        df = load_sleep_data('p01')
        
    Note:
        To extend this to multiple participants, wrap this function in a loop:
        
        for pid in range(1, 17):  # p01-p16
            df = load_sleep_data(f'p{pid:02d}')
            if df is not None:
                # Process participant sleep data
    """
    
    # Construct the path to the sleep_score.csv file
    # Directory structure: data/raw/PMdata/osfstorage-archive/pmdata/{participant_id}/fitbit/
    base_path = os.path.join(
        'data', 'raw', 'PMdata', 'osfstorage-archive', 'pmdata',
        participant_id, 'fitbit', 'sleep_score.csv'
    )
    
    # Check if the file exists before attempting to load
    if not os.path.exists(base_path):
        print(f"Warning: File not found for {participant_id} at {base_path}")
        return None
    
    # Load the CSV file
    try:
        df = pd.read_csv(base_path)
        print(f"Successfully loaded sleep data for {participant_id}")
        return df
    except Exception as e:
        print(f"Error loading data for {participant_id}: {e}")
        return None


def main():
    """
    Main execution block: Load and display sample wellness data for p01.
    
    This demonstrates the data_loader functionality and verifies the data pipeline.
    """
    
    # Load wellness data for participant p01
    participant_id = 'p01'
    df = load_participant_data(participant_id)
    
    # Display results if data was successfully loaded
    if df is not None:
        print(f"\n--- Preview of {participant_id} Wellness Data ---")
        print(df.head())
        print(f"\n--- Data Shape ---")
        print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    else:
        print(f"Failed to load data for {participant_id}")


if __name__ == '__main__':
    main()
