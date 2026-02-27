from setuptools import setup, find_packages

setup(
    name="algo_trading_lab",
    version="0.1.0",
    packages=find_packages("src"),
    package_dir={"": "src"},
    install_requires=[
        "pandas",
        "numpy",
        "python-dotenv",
        "matplotlib",
        "seaborn",
        "python-binance",
        "polygon-api-client",
        "pyarrow",
        "optuna"
    ],

)
