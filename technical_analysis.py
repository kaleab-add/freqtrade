import pandas as pd
from pandas import DataFrame
import numpy as np

def generate_moving_average_signals(dataframe: DataFrame, short_window: int = 20, long_window: int = 50) -> DataFrame:
    """
    Generates trading signals based on a simple moving average (SMA) crossover strategy.

    - A 'buy' signal (golden cross) is generated when the short-term SMA crosses above the long-term SMA.
    - A 'sell' signal (death cross) is generated when the short-term SMA crosses below the long-term SMA.
    - A 'short' signal is also generated on a death cross, intended for entering short positions.

    Args:
        dataframe (DataFrame): A pandas DataFrame containing at least a 'close' column.
        short_window (int): The lookback period for the short-term SMA. Defaults to 20.
        long_window (int): The lookback period for the long-term SMA. Defaults to 50.

    Returns:
        DataFrame: The original DataFrame augmented with the following columns:
                   - 'sma_short': The calculated short-term SMA.
                   - 'sma_long': The calculated long-term SMA.
                   - 'buy': Binary signal for entering a long position.
                   - 'sell': Binary signal for exiting a long position.
                   - 'short': Binary signal for entering a short position.
    """
    if 'close' not in dataframe.columns:
        raise ValueError("Input DataFrame must contain a 'close' column.")

    df = dataframe.copy()

    # --- 1. Calculate SMAs ---
    df['sma_short'] = df['close'].rolling(window=short_window, min_periods=1).mean()
    df['sma_long'] = df['close'].rolling(window=long_window, min_periods=1).mean()

    # --- 2. Initialize Signal Columns ---
    df['buy'] = 0
    df['sell'] = 0
    df['short'] = 0

    # --- 3. Implement Crossover Logic ---
    # A "Golden Cross" (buy signal for long positions, exit for short positions)
    buy_condition = (
        (df['sma_short'] > df['sma_long']) &
        (df['sma_short'].shift(1) <= df['sma_long'].shift(1))
    )

    # A "Death Cross" (sell signal for long positions, entry for short positions)
    sell_condition = (
        (df['sma_short'] < df['sma_long']) &
        (df['sma_short'].shift(1) >= df['sma_long'].shift(1))
    )

    df.loc[buy_condition, 'buy'] = 1
    df.loc[sell_condition, 'sell'] = 1
    df.loc[sell_condition, 'short'] = 1  # A death cross is also a signal to go short

    print(
        f"Generated {df['buy'].sum()} buy, {df['sell'].sum()} sell, "
        f"and {df['short'].sum()} short signals."
    )

    return df


# --- Example Usage ---
if __name__ == '__main__':
    # Create a sample DataFrame with dummy price data.
    # We'll create a trend that goes down, then up, to trigger both a sell/short and a buy signal.
    price_data = (
        list(range(100, 70, -1)) +  # Downward trend
        list(range(70, 110, 1))      # Upward trend
    )

    sample_df = pd.DataFrame({'close': price_data})

    print("--- Running SMA Crossover Strategy on Sample Data ---")
    # Generate signals using a shorter window for demonstration purposes
    result_df = generate_moving_average_signals(sample_df, short_window=5, long_window=10)

    # Print the rows where a signal occurred to see the results clearly.
    print("\n--- Signal Occurrences ---")
    signal_rows = result_df[(result_df['buy'] == 1) | (result_df['sell'] == 1) | (result_df['short'] == 1)]

    # Display relevant columns for clarity
    print(signal_rows[['close', 'sma_short', 'sma_long', 'buy', 'sell', 'short']])

    # You can also print the full DataFrame to see all calculations
    # print("\n--- Full DataFrame with Signals ---")
    # print(result_df)