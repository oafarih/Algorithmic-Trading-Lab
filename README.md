# Trading Backtester

A comprehensive, production-ready backtesting framework for algorithmic trading strategies. Built with Python, this library provides powerful tools for developing, testing, and optimizing trading strategies across multiple asset classes including cryptocurrencies, stocks, and forex.

## Features

- **Multiple Strategy Base Classes**: Choose between vectorized (`StrategyVectBase`) or iterative (`StrategyBase`) execution models for optimal performance
- **Comprehensive Technical Indicators**: 18+ moving average types (SMA, EMA, WMA, HMA, DEMA, TEMA, TRIMA, ZLEMA, RMA, FRAMA, SINWMA, SWMA, SSF, ALMA, KAMA, VAMA, VWMA, NWMA) plus RSI, ATR, ADX, and many more
- **Genetic Algorithm Optimization**: Built-in optimization using PyGAD for parameter tuning
- **Walk-Forward Testing**: Robust walk-forward analysis to prevent overfitting and validate strategy performance
- **Portfolio Optimization**: Multi-asset portfolio backtesting with dynamic weight optimization
- **Multi-Market Support**: Native support for crypto, stocks, and forex markets
- **Realistic Trading Simulation**: Commission modeling, leverage support, stop-loss, and take-profit orders
- **Flexible Data Loading**: Support for time bars, volume bars, dollar bars, and Heiken Ashi bars
- **Comprehensive Statistics**: Detailed performance metrics including returns, drawdowns, win rate, profit factor, and more

## Installation

### Prerequisites

- Python 3.8 or higher
- pip or uv package manager

### Install Dependencies

```bash
pip install -r requirements.txt
```

Or if using uv:

```bash
uv pip install -r requirements.txt
```

### Environment Setup

Create a `.env` file in the project root with the following variables:

```env
root_path=/path/to/your/data/directory
path_crypto=crypto
path_stocks=stocks
path_forex=forex
file_extension=.parquet
```

## Quick Start

### Loading Data

```python
from backtester.data.loader import AssetsLoader

# Load cryptocurrency data
loader = AssetsLoader('BTC', market='crypto', fill_bars=True)
data = loader.time_bars(timeframe='hour', freq=1)

# Load stock data
loader = AssetsLoader('AAPL', market='stocks', fill_bars=True)
data = loader.time_bars(timeframe='day', freq=1)
```

### Running a Simple Backtest

```python
from backtester.backtest.backtesting import Backtest
from backtester.strategy.strategies import YourStrategy

# Initialize backtest
bt = Backtest(strategy=YourStrategy, market_side='long', commission=0.001)

# Run backtest
trades, stats = bt.bt_strategy_run(data=data, **strategy_params)

# View results
print(stats)
```

## Architecture

The Trading Backtester is built with a modular architecture:

### Core Components

- **Strategy Base Classes** (`backtester/strategy/blueprint.py`):
  - `StrategyBase`: Iterative execution model for complex position management
  - `StrategyVectBase`: Vectorized execution for high-performance signal generation

- **Backtest Engine** (`backtester/backtest/backtesting.py`):
  - `Backtest`: Main backtesting class with optimization and walk-forward capabilities
  - Supports single asset and multi-asset portfolio backtesting

- **Technical Analysis** (`backtester/technical/`):
  - `TechnicalAnalysis`: Comprehensive indicator library
  - `MovingAverage`: 18+ moving average implementations
  - `SwingPoints`: Swing point detection and retracement analysis
  - `CandlePatterns`: Candlestick pattern recognition

- **Data Management** (`backtester/data/`):
  - `AssetsLoader`: Flexible data loading with multiple bar types
  - Support for parquet, CSV, and other formats

## Example: SMA Crossover Strategy

Here's a complete example of implementing a Simple Moving Average (SMA) crossover strategy:

### Strategy Implementation

```python
import pandas as pd
from backtester.strategy.blueprint import StrategyVectBase
from backtester.technical import TechnicalAnalysis

class SMACrossover(StrategyVectBase):
    """
    Simple Moving Average Crossover Strategy
    
    Entry: Fast SMA crosses above Slow SMA (golden cross)
    Exit: Fast SMA crosses below Slow SMA (death cross)
    """
    
    def __init__(
        self,
        data: pd.DataFrame,
        market_side: str = 'long',
        commission: float = 0.001,
        **kwargs
    ) -> None:
        """Initialize the SMA Crossover strategy"""
        self._index = data.index
        super().__init__(data, market_side, commission)
        self.kwargs = kwargs
    
    def on_start(self) -> None:
        """Calculate indicators and generate signals"""
        
        # Get strategy parameters
        period_fast = self.kwargs.get('period_fast', 50)
        period_slow = self.kwargs.get('period_slow', 200)
        
        # Validate parameters
        if period_fast >= period_slow:
            # Invalid parameters - no signals
            self.long_entry = pd.Series(False, index=self._index)
            self.long_exit = pd.Series(False, index=self._index)
            self.short_entry = pd.Series(False, index=self._index)
            self.short_exit = pd.Series(False, index=self._index)
            return
        
        # Initialize technical analysis
        ta = TechnicalAnalysis(self.data)
        
        # Calculate moving averages using the MovingAverage class
        sma_fast = ta.ma.SMA('Close', period=period_fast)
        sma_slow = ta.ma.SMA('Close', period=period_slow)
        
        # Generate signals
        # Long entry: fast SMA crosses above slow SMA
        # Long exit: fast SMA crosses below slow SMA
        self.long_entry = (sma_fast > sma_slow) & (sma_fast.shift(1) <= sma_slow.shift(1))
        self.long_exit = (sma_fast < sma_slow) & (sma_fast.shift(1) >= sma_slow.shift(1))
        
        # Short entry: fast SMA crosses below slow SMA
        # Short exit: fast SMA crosses above slow SMA
        self.short_entry = (sma_fast < sma_slow) & (sma_fast.shift(1) >= sma_slow.shift(1))
        self.short_exit = (sma_fast > sma_slow) & (sma_fast.shift(1) <= sma_slow.shift(1))
```

### Running the Backtest

```python
from backtester.data.loader import AssetsLoader
from backtester.backtest.backtesting import Backtest

# Note: Make sure to define SMACrossover class (from example above) before running this

# Load data
loader = AssetsLoader('BTC', market='crypto', fill_bars=True)
data = loader.time_bars(timeframe='day', freq=1)

# Initialize backtest with strategy
bt = Backtest(
    strategy=SMACrossover,
    market_side='long',
    commission=0.001
)

# Run backtest with parameters
trades, stats = bt.bt_strategy_run(
    data=data,
    period_fast=50,
    period_slow=200
)

# Display results
print("=== Backtest Statistics ===")
print(f"Total Returns: {stats['Returns']:.2%}")
print(f"Max Drawdown: {stats['Max Drawdown']:.2%}")
print(f"Number of Trades: {stats['Number Of Trades']:.0f}")
print(f"Win Rate: {stats['Win Rate']:.2%}")
print(f"Profit Factor: {stats['Profit Factor']:.2f}")
print(f"Buy & Hold Returns: {stats['Returns BnH']:.2%}")
```

### Interpreting Results

The backtest returns two main objects:

1. **Trades DataFrame**: Contains detailed information about each trade
   - `EntryTime`, `ExitTime`: Trade timestamps
   - `EntryPrice`, `ExitPrice`: Trade prices
   - `ReturnPct`: Percentage return per trade
   - `EquityCurve`: Cumulative equity curve

2. **Stats Series**: Key performance metrics
   - `Returns`: Total strategy returns
   - `Max Drawdown`: Maximum drawdown percentage
   - `Number Of Trades`: Total number of trades executed
   - `Win Rate`: Percentage of profitable trades
   - `Profit Factor`: Ratio of gross profit to gross loss
   - `Returns BnH`: Buy and hold benchmark returns

## Project Structure

```
trading_backtester/
├── backtester/
│   ├── backtest/
│   │   ├── backtesting.py      # Main backtesting engine
│   │   └── modeling.py          # Statistical modeling
│   ├── data/
│   │   ├── loader.py            # Data loading utilities
│   │   ├── resampling.py        # Data resampling
│   │   ├── scraper.py           # Data scraping
│   │   └── base/                # Market data directories
│   │       ├── crypto/          # Cryptocurrency data
│   │       ├── stocks/          # Stock market data
│   │       └── forex/           # Forex market data
│   ├── runner.py                # High-level execution runner
│   ├── split/
│   │   ├── walk_forward.py      # Walk-forward split logic
│   │   └── purge.py             # Data purging utilities
│   ├── strategy/
│   │   ├── blueprint.py         # Strategy base classes
│   │   ├── strategies.py        # Built-in strategies
│   │   ├── gpu_blueprint.py    # GPU-accelerated strategies
│   │   └── machine_learning.py  # ML-based strategies
│   └── technical/
│       ├── technical_analysis.py  # Technical indicators
│       ├── moving_average.py      # Moving average implementations
│       ├── swing_points.py        # Swing point detection
│       ├── candlestick_patterns.py # Candlestick patterns
│       └── indicator_filter.py    # Indicator filtering
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Docker configuration
└── README.md                    # This file
```

## Advanced Features

### Strategy Optimization

Optimize strategy parameters using genetic algorithms:

```python
# Define parameter search space
opt_kwargs = {
    'num_generations': 100,
    'num_parents_mating': 4,
    'sol_per_pop': 20,
    'num_genes': 2,
    'gene_space': [
        {'low': 20, 'high': 100, 'step': 5},   # period_fast
        {'low': 100, 'high': 300, 'step': 10}  # period_slow
    ],
    'gene_type': [int, int]
}

# Run optimization
trades, stats, ga_instance = bt.bt_strategy_optimize(
    data=data,
    objective='Returns_MaxDrawdown_Ratio',
    **opt_kwargs
)
```

### Walk-Forward Testing

Validate strategy robustness with walk-forward analysis:

```python
from backtester.split import WalkForwardSplit

# Configure walk-forward parameters
opt_ts_kwargs = {
    'tf': 'year',
    'n_train': 3,      # 3 years training
    'n_test': 1,       # 1 year testing
    'anchored': True   # Anchored walk-forward
}

# Run walk-forward optimization
trades, stats, stats_opt = bt.ft_optimize(
    data=data,
    objective='Returns_MaxDrawdown_Ratio',
    opt_ts_kwargs=opt_ts_kwargs,
    opt_st_kwargs=opt_kwargs
)
```

### Portfolio Optimization

Optimize multi-asset portfolios:

```python
# Load multiple assets
data = {
    'BTC': AssetsLoader('BTC', 'crypto').time_bars('day', 1),
    'ETH': AssetsLoader('ETH', 'crypto').time_bars('day', 1),
    'SOL': AssetsLoader('SOL', 'crypto').time_bars('day', 1)
}

# Run strategy on all assets
trades, stats, assets_trades, assets_stats = bt.bt_strategy_run(
    data=data,
    period_fast=50,
    period_slow=200
)

# Optimize portfolio weights
trades, stats, weights = bt.bt_portfolio_optimize(
    data=data,
    assets_trades=assets_trades,
    objective='Returns_MaxDrawdown_Ratio',
    **portfolio_opt_kwargs
)
```

## Technical Indicators

The framework provides a comprehensive set of technical indicators:

### Moving Averages
- SMA, EMA, WMA, HMA, DEMA, TEMA, TRIMA, ZLEMA, RMA
- FRAMA, SINWMA, SWMA, SSF, ALMA, KAMA, VAMA, VWMA, NWMA

### Oscillators
- RSI, Stochastic, MACD, ADX, CCI, Williams %R

### Volatility
- ATR, Bollinger Bands, Donchian Channels

### Volume
- Volume indicators and volume-weighted averages

See `backtester/technical/technical_analysis.py` for the complete list.
## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## License

This project is open source and available for use and modification.

---

**Happy Backtesting!** 📈

