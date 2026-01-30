import pandas as pd

def DynamicResample(df: pd.DataFrame, timeframe: str, freq: int) -> pd.DataFrame:
    '''
    Dynamic Resampling

    Parameters
    ----------
    df : pd.DataFrame
        The input data to resample.
    timeframe : str
        The timeframe to resample the data.
    freq : int
        The frequency to resample the data.

    Returns
    -------
    df_resampled : pd.DataFrame
        The resampled data based on the given timeframe.
    '''
    tfs = {'year': 'YS', 'quarter': 'QS', 'month': 'MS', 'day': 'D', 'hour': 'h', 'minute': 'min'}
    idx_resample = {
        'minute': [df.index.minute // freq, df.index.hour, df.index.day, df.index.month, df.index.quarter, df.index.year],
        'hour': [df.index.hour // freq, df.index.day, df.index.month, df.index.quarter, df.index.year],
        'day': [df.index.day // freq, df.index.month, df.index.quarter, df.index.year],
        'month': [df.index.month // freq, df.index.quarter, df.index.year],
        'quarter': [df.index.quarter // freq, df.index.year],
        'year': [df.index.year // freq]
    }
    
    tf = f'{freq}{tfs[timeframe]}'
    df_resampled = df.groupby(idx_resample[timeframe]).agg({'High': 'cummax', 'Low': 'cummin', 'Volume': 'cumsum'})
    df_resampled = df_resampled.join(df.resample(tf).agg({'Open': 'first'})).ffill()
    df_resampled['Close'] = df['Close']
    df_resampled = df_resampled[['Open', 'High', 'Low', 'Close', 'Volume']]
    
    return df_resampled

def RollingResample(df: pd.DataFrame, freq: int) -> pd.DataFrame:
    '''
    Rolling Resampling

    Parameters
    ----------
    df : pd.DataFrame
        The input data to resample.
    freq : int
        The frequency to resample the data.

    Returns
    -------
    df_resampled : pd.DataFrame
        The resampled data based on the given frequency.
    '''
    df_resampled = df.rolling(freq).agg({'High': 'max', 'Low': 'min', 'Volume': 'sum'})
    df_resampled['Open'] = df['Open'].shift(freq-1)
    df_resampled['Close'] = df['Close']
    df_resampled = df_resampled[['Open', 'High', 'Low', 'Close', 'Volume']]
    
    return df_resampled