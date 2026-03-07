from setuptools import setup, find_packages

setup(
    name="algo_trading_lab",
    version="0.1.0",
    packages=find_packages("src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy>=2.3.3",
        "pandas>=2.3.3",
        "scipy>=1.17.0",
        "matplotlib>=3.10.8",
        "seaborn>=0.13.2",
        "python-dotenv>=1.1.1",
        "optuna>=4.7.0",
        "python-binance>=1.0.29",
        "polygon-api-client>=1.15.3",
        "pyarrow>=21.0.0",
        "ipywidgets>=8.1.8",
        "joblib>=1.5.3",
        "setuptools>=80.9.0",
    ],

)
