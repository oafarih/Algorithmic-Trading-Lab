import os
import time
import asyncio
from pathlib import Path
from typing import List

import pandas as pd
from dotenv import load_dotenv
from binance import Client
from polygon import RESTClient

load_dotenv()

class AssetsScraper:
    """Class to scrape and store market data for various assets"""

    def __init__(self, market: str) -> None:
        """
        Initialize the scraper with API clients and database directory for the market.

        Parameters
        ----------
        market : str
            One of 'crypto', 'stocks', 'forex'.

        Raises
        ------
        ValueError
            If market is not one of the allowed values.
        """

        self.market = market.lower()
        if self.market not in ['crypto', 'stocks', 'forex']:
            raise ValueError("Market must be 'crypto', 'stocks', or 'forex'.")

        self.file_extension = '.parquet'
        self.directory = Path(__file__).resolve().parents[2] / 'database' / self.market
        os.makedirs(self.directory, exist_ok=True)
        self.assets = self.get_market_assets()

        self.client_binance = Client()
        self.client_polygon = RESTClient(api_key=os.getenv('api_key_polygon'))

    def get_market_assets(self) -> List[str]:
        """
        Return the list of assets for the specified market.

        Returns
        -------
        List[str]
            Asset symbols (e.g. ticker names) for the market.
        """
        return [
            f.split(self.file_extension)[0]
            for f in os.listdir(self.directory)
            if f.endswith(self.file_extension)
        ]

    def get_data_binance(self, asset: str, start: str, end: str) -> pd.DataFrame:
        """
        Fetch historical OHLCV data from Binance.

        Parameters
        ----------
        asset : str
            Symbol (e.g. BTC, ETH).
        start : str
            Start date 'YYYY-MM-DD'.
        end : str
            End date 'YYYY-MM-DD'.

        Returns
        -------
        pd.DataFrame
            OHLCV with Time index; empty DataFrame on error or no data.
        """

        asset_symbol = f"{asset}USDT" if self.market == 'crypto' else asset

        try:
            klines = self.client_binance.get_historical_klines(
                symbol=asset_symbol,
                interval=Client.KLINE_INTERVAL_1MINUTE,
                start_str=start,
                end_str=end
            )

            if not klines:
                print(f"[Binance] No data for {asset}")
                return pd.DataFrame()

            klines_columns = [
                'Open Time', 'Open', 'High', 'Low', 'Close', 'Volume', 'Close Time',
                'Quote Asset Volume', 'Number of Trades',
                'Taker Buy Base Asset Volume', 'Taker Buy Quote Asset Volume', 'Ignore'
            ]

            df = pd.DataFrame(klines, columns=klines_columns)\
                .loc[:, ['Open Time', 'Open', 'High', 'Low', 'Close', 'Volume']]\
                .rename(columns={'Open Time': 'Time'})\
                .set_index('Time')

            df.index = pd.to_datetime(df.index, unit='ms')
            df = df.astype(float)
            return df

        except Exception as e:
            print(f"[Binance] Error fetching {asset}: {e}")
            return pd.DataFrame()

    def store_data_binance(self, asset: str) -> None:
        """Store Binance data in parquet format"""

        file_path = os.path.join(self.directory, f'{asset}{self.file_extension}')

        if os.path.exists(file_path):
            df = pd.read_parquet(file_path)
            start_date = df.index[-1].normalize().strftime('%Y-%m-%d')
            df = df[df.index < start_date]

        else:
            df = pd.DataFrame()
            start_date = '2010-01-01'

        end_date = (pd.Timestamp.now().normalize() + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        new_data = self.get_data_binance(asset=asset, start=start_date, end=end_date)

        if not new_data.empty:
            new_df = pd.concat([df, new_data], axis=0).sort_index()
            new_df = new_df[~new_df.index.duplicated(keep='last')]
            new_df.to_parquet(file_path)
            print(f"[Binance] Data for {asset} stored successfully.")

        else:
            print(f"[Binance] No new data to store for {asset}.")

    def store_all_binance_data(self, assets: List[str]) -> None:
        """Store data for all Binance assets"""

        for asset in assets:
            self.store_data_binance(asset)

    def get_data_binance_wrapper(self, asset: str) -> pd.DataFrame:
        """
        Wrapper to fetch Binance data synchronously (from last stored date or 2010-01-01).

        Parameters
        ----------
        asset : str
            Symbol (e.g. BTC, ETH).

        Returns
        -------
        pd.DataFrame
            OHLCV from Binance.
        """

        file_path = os.path.join(self.directory, f'{asset}{self.file_extension}')

        if os.path.exists(file_path):
            df = pd.read_parquet(file_path)
            start_date = df.index[-1].normalize().strftime('%Y-%m-%d')
        else:
            start_date = '2010-01-01'

        end_date = (pd.Timestamp.now().normalize() + pd.Timedelta(days=1)).strftime('%Y-%m-%d')

        return self.get_data_binance(asset=asset, start=start_date, end=end_date)

    async def store_data_binance_async(self, asset: str) -> None:
        """Asynchronously store Binance data in parquet format (runs sync fetch in thread)"""

        loop = asyncio.get_event_loop()
        new_data = await loop.run_in_executor(None, self.get_data_binance_wrapper, asset)

        if not new_data.empty:
            file_path = os.path.join(self.directory, f'{asset}{self.file_extension}')

            if os.path.exists(file_path):
                df = pd.read_parquet(file_path)
                start_date = df.index[-1].normalize()
                df = df[df.index < start_date]
            else:
                df = pd.DataFrame()

            new_df = pd.concat([df, new_data], axis=0).sort_index()
            new_df = new_df[~new_df.index.duplicated(keep='last')]
            new_df.to_parquet(file_path)
            print(f"[Binance] Data for {asset} stored successfully.")

        else:
            print(f"[Binance] No new data to store for {asset}.")

    async def store_all_binance_data_async(self, assets: List[str]) -> None:
        """Asynchronously store data for all Binance assets"""

        tasks = [self.store_data_binance_async(asset) for asset in assets]
        await asyncio.gather(*tasks)

    def get_data_polygon(self, asset: str, start: str, end: str) -> pd.DataFrame:
        """Fetch historical data from Polygon"""

        asset_symbol = f"C:{asset}" if self.market == 'forex' else asset

        try:
            bars = self.client_polygon.get_aggs(
                ticker=asset_symbol,
                multiplier=1,
                timespan='minute',
                from_=start,
                to=end
            )

            if not bars:
                print(f"[Polygon] No data for {asset}")
                return pd.DataFrame()

            bars = [bar.__dict__ for bar in bars]
            df = pd.DataFrame(bars)\
                .loc[:, ['timestamp', 'open', 'high', 'low', 'close', 'volume']]\
                .rename(columns={
                    col_name: col_name.capitalize() if col_name != 'timestamp' else 'Time' for col_name in bars[0].keys()
                }).set_index('Time')

            df.index = pd.to_datetime(df.index, unit='ms')
            df = df.astype(float)
            return df

        except Exception as e:
            print(f"[Polygon] Error fetching {asset}: {e}")
            return pd.DataFrame()

    def store_data_polygon(self, asset: str) -> None:
        """Store Polygon data in parquet format"""

        file_path = os.path.join(self.directory, f'{asset}{self.file_extension}')

        if not os.path.exists(file_path):
            df = pd.DataFrame()
            start_date = pd.Timestamp.now().normalize() - pd.Timedelta(days=730)

        else:
            df = pd.read_parquet(file_path)
            if not df.empty:
                start_date = df.index[-1].normalize()
                df = df[df.index < start_date]
            else:
                start_date = pd.Timestamp.now().normalize() - pd.Timedelta(days=730)

        end_date = pd.Timestamp.now().normalize() + pd.Timedelta(days=1)
        batch_delta = pd.Timedelta(days=2) if self.market == 'forex' else pd.Timedelta(days=4)

        new_data = []
        while start_date <= end_date:

            batch_end = min(start_date + batch_delta, end_date)
            batch = self.get_data_polygon(asset, start_date.strftime('%Y-%m-%d'), batch_end.strftime('%Y-%m-%d'))

            if not batch.empty:
                new_data.append(batch)

            start_date = batch_end + pd.Timedelta(days=1)
            time.sleep(12.5)

        if new_data:
            new_df = pd.concat([df]+new_data, axis=0).sort_index()
            new_df = new_df[~new_df.index.duplicated(keep='last')]
            new_df.to_parquet(file_path)
            print(f"[Polygon] Data for {asset} stored successfully.")

        else:
            print(f"[Polygon] No new data to store for {asset}.")

    def store_all_polygon_data(self, assets: List[str]) -> None:
        """Store data for all Polygon assets"""

        for asset in assets:
            self.store_data_polygon(asset)

    def store(self) -> None:
        """Store data for all assets in the specified market"""

        if self.market == 'crypto':
            #self.store_all_binance_data(self.assets)
            asyncio.run(self.store_all_binance_data_async(self.assets))
        elif self.market in ['stocks', 'forex']:
            self.store_all_polygon_data(self.assets)
        else:
            raise ValueError("Invalid market specified. Choose from 'crypto', 'stocks', or 'forex'")

if __name__ == "__main__":
    markets = [
        'crypto',
        #'stocks',
        #'forex'
    ]
    for market in markets:
        scraper = AssetsScraper(market)
        scraper.store()
