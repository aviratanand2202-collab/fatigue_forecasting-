import pandas as pd


def convert_to_long_format(merged_df, participant_id):
    """
    Convert a DataFrame to long format suitable for time series forecasting.
    
    Parameters:
    -----------
    merged_df : pd.DataFrame
        DataFrame containing a 'fatigue' column
    participant_id : str or int
        Identifier for the participant
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with columns ['unique_id', 'ds', 'y']
    """
    # Reset index and rename to 'ds'
    df = merged_df.reset_index()
    df = df.rename(columns={'index': 'ds'})
    
    # Rename 'fatigue' column to 'y'
    df = df.rename(columns={'fatigue': 'y'})
    
    # Add 'unique_id' column
    df['unique_id'] = participant_id
    
    # Ensure 'ds' is numeric
    df['ds'] = pd.to_numeric(df['ds'], errors='coerce')
    
    # Select and return only the required columns
    return df[['unique_id', 'ds', 'y']]
