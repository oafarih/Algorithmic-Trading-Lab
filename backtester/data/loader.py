import os
from typing import Union

import pandas as pd
import numpy as np
from dotenv import load_dotenv

class AssetsLoader:
    """Class to load asset data from the specified market directory"""

    def __init__(self, asset: str, market: str, df: Union[pd.DataFrame, None] = None, fill_bars: bool = False):
        """Initialize the loader with asset name and market type"""
        load_dotenv()

        self.asset = asset
        self.market = market.lower()

        if self.market not in ['crypto', 'stocks', 'forex']:
            raise ValueError("Market must be 'crypto', 'stocks', or 'forex'.")

        self.directory = os.path.join(os.getenv('root_path'), os.getenv(f'path_{self.market}'))
        self.file_extension = os.getenv('file_extension')
        self.df = self._get_data(fill_bars) if df is None else df

    def _get_data(self, fill_bars: bool = False) -> pd.DataFrame:
        '''
        Get and preprocess OHLCV data, filling any missing bars

        Returns
        -------
        df : pd.DataFrame
            The OHLCV data for the asset.
        '''

        file_path = os.path.join(self.directory, f"{self.asset}{self.file_extension}")
        if not os.path.exists(file_path):
            raise ValueError(f"Asset '{self.asset}' not found at path: {self.directory}")

        df = pd.read_parquet(file_path, engine='pyarrow')
        df = self._fill_missing_bars(df) if fill_bars else df[df['Volume'] > 0]
        df.attrs['name'] = self.asset

        return df

    def _fill_missing_bars(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fill missing timestamps by simulating 0% return bars (Volume = 0)

        Parameters
        ----------
        df : pd.DataFrame
            The DataFrame containing OHLCV data with a 'Time' index.

        Returns
        -------
        pd.DataFrame
            The DataFrame with missing timestamps filled.
        """

        df = df.sort_index()

        full_range = pd.date_range(df.index.min(), df.index.max(), freq='1min')

        if self.market == 'stocks':
            full_range = full_range[full_range.dayofweek < 5]
            full_range = full_range[full_range.indexer_between_time('08:00', '23:59')]
        elif self.market == 'forex':
            full_range = full_range[full_range.dayofweek < 5]

        df_reindexed = df.reindex(full_range)

        df_reindexed['Close'] = df_reindexed['Close'].ffill()
        df_reindexed['Volume'] = df_reindexed['Volume'].fillna(0)

        for col in ['Open', 'High', 'Low']:
            df_reindexed[col] = df_reindexed[col].fillna(df_reindexed['Close'])

        return df_reindexed

    def time_bars(self, timeframe: str = 'minute', freq: int = 1) -> pd.DataFrame:
        '''
        Time Bars

        Parameters
        ----------
        timeframe : str
            The timeframe to resample the data.
        freq : int
            The frequency to resample the data.

        Returns
        -------
        data : pd.DataFrame
            The resampled data based on the given timeframe.
        '''
        tfs = {
            'year': 'YS',
            'quarter': 'QS',
            'month': 'MS',
            'week': 'W-MON',
            'day': 'D',
            'hour': 'h',
            'minute': 'min'
        }
        if timeframe == 'minute' and freq == 1:
            return self.df
        tf = f'{freq}{tfs[timeframe]}'
        data = self.df.resample(
            rule=tf, closed='left', label='left'
        ).agg({
            'Open': 'first',
            'High': 'max',
            'Low': 'min',
            'Close': 'last',
            'Volume': 'sum'
        }).dropna()

        return data

    def volume_bars(self, n_mean: int = 50, volume_threshold: int = 0) -> pd.DataFrame:
        '''
        Volume Bars

        Parameters
        ----------
        n_mean : int
            The multiplier of the average volume to resample the data.
        volume_threshold : int
            The volume threshold to resample the data.

        Returns
        -------
        data : pd.DataFrame
            The resampled data based on the average volume or given volume threshold.
        '''
        data = self.df.reset_index().copy()

        if volume_threshold <= 0:
            weights = np.arange(1, len(data)+1, 1)
            volume_threshold = ((data.Volume * weights).sum() // weights.sum()) * n_mean

        data['bucket'] = data.Volume.cumsum() // volume_threshold
        data = data\
                .groupby('bucket')\
                    .agg({
                        'Time': 'first',
                        'Open': 'first',
                        'High': 'max',
                        'Low': 'min',
                        'Close': 'last',
                        'Volume': 'sum'
                    }).set_index('Time')
        return data

    def dollar_bars(self, n_mean: int = 50, dollar_threshold: int = 0) -> pd.DataFrame:
        '''
        Dollar Bars

        Parameters
        ----------
        n_mean : int
            The multiplier of the average dollar volume to resample the data.
        dollar_threshold : int
            The dollar threshold to resample the data.

        Returns
        -------
        data : pd.DataFrame
            The resampled data based on the average dollar volume or given dollar threshold.
        '''
        data = self.df.reset_index().copy()
        data['dollar_volume'] = data.Volume * ((data.High + data.Low) / 2)

        if dollar_threshold <= 0:
            weights = np.arange(1, len(data)+1, 1)
            dollar_threshold = ((data['dollar_volume'] * weights).sum() // weights.sum()) * n_mean

        data['bucket'] = data['dollar_volume'].cumsum() // dollar_threshold
        last_bucket = data['bucket'].iloc[-1]
        last_dollar_volume = data.loc[data['bucket']== last_bucket, 'dollar_volume'].sum()

        if last_dollar_volume < dollar_threshold:
            data = data[data['bucket'] != last_bucket]

        data = data\
                .groupby('bucket')\
                    .agg({
                        'Time': 'first',
                        'Open': 'first',
                        'High': 'max',
                        'Low': 'min',
                        'Close': 'last',
                        'Volume': 'sum'
                    }).set_index('Time')
        return data

    def heiken_ashi_bars(self, timeframe: str = 'minute', freq: int = 1) -> pd.DataFrame:
        '''
        Heiken Ashi Bars

        Parameters
        ----------
        timeframe : str
            The timeframe to resample the data.
        freq : int
            The frequency to resample the data.

        Returns
        -------
        data_heiken_ashi : pd.DataFrame
            The resampled heiken ashi data based on the given timeframe.
        '''
        data = self.time_bars(timeframe, freq)

        data_heiken_ashi = data.copy()
        data_heiken_ashi['Close'] = (data['Open'] + data['High'] + data['Low'] + data['Close']) / 4
        data_heiken_ashi['Open'] = (data['Open'].shift() + data['Close'].shift()).fillna(data['Open'].iloc[0]) / 2
        data_heiken_ashi['High'] = data[['High', 'Open', 'Close']].max(axis=1)
        data_heiken_ashi['Low'] = data[['Low', 'Open', 'Close']].min(axis=1)
        return data_heiken_ashi
