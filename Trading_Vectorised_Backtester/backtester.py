import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from copy import copy


class Trading_Backtester:
    """
    A backtesting framework for evaluating three fundamental
    algorithmic trading strategies: simple moving average, momentum
    and mean reversion strategies.

    Initialisation parameters:
    closing_prices (pd.DataFrame):
             DataFrame with closing prices of asset.
    initial_capital (float):
             Specifies initial value of portfolio for backtest.

    Methods:
    SMA_strategy(short_SMA_length, long_SMA_length):
             Implements simple moving average trading strategy.

    momentum_strategy(window_length, method="SMA_RET"):
             Implements time series momentum strategy.

    mean_reversion_strategy(SMA_length):
             Implements mean reversion trading strategy.

    backest(max_drawdown=0, transaction_cost, plot=True):
             Simulates changes in the portfolio's value overtime
             under a particular strategy vs if no trades are made.

    performance_metrics():
             Computes some key performance metrics, such as total
             return, CAGR, Sharpe Ratio, and maximum drawdown."""

    def __init__(self, closing_prices, initial_capital):
        self.closing_prices = copy(closing_prices)  # access raw data
        self.initial_capital = initial_capital      # access initial capital
        self.strategy_df_dict = {}                  # dictionary of strategies
        self.backtest_df_dict = {}

    def SMA_strategy(self, short_SMA_length, long_SMA_length):
        """
        Generate SMA trading positions based on short-term and long-term
        averages.
        Long signal (1) generated if  short SMA > long SMA.
        Short signal (-1) generated if short SMA < long SMA.
        Shift Signals forward by one day to form executable positions.

        Args:
        closing_prices (pd.DataFrame): DataFrame with a 'Close' column.
        short_SMA_length (int): Window length for the short-term SMA.
        long_SMA_length (int): Window length for the long-term SMA.

        Returns:
        pd.DataFrame: DataFrame of closing prices, short smas, long smas,
        log returns and trading positions (1 or -1), indexed by date.
        """
        # access closing prices
        data = self.closing_prices.copy()
        # create two new columns for short and long moving averages
        data['Short_SMA'] = \
            data['Close'].rolling(short_SMA_length).mean()
        data['Long_SMA'] = \
            data['Close'].rolling(long_SMA_length).mean()
        # create column of log returns (helpful when applying backtest method)
        data['Log Returns'] = np.log(
            data['Close'] / (data['Close']).shift(1))
        # Create column of unshifted trading strategy positions
        data['Positions'] = np.where(
            data['Short_SMA'] > data['Long_SMA'], 1, -1)
        # initially do buy-and-hold when we don't have enough data
        data.loc[data['Short_SMA'].isna() | data['Long_SMA'].isna(), 'Positions'] = 1
        # shift column down by one
        data['Positions'] = data['Positions'].shift(1)
        data['Positions'].iloc[0] = 1

        # add new dataframe to self.strategy_df_dict
        self.strategy_df_dict['SMA_strategy'] = data

        return data

    def momentum_strategy(self, window_length, method="SMA_RET"):
        """
        Generate time series momentum trading positions with choice from two
        methods:
        method 1 (default argument): "SMA_RET" - simple moving average of
        returns.
        method 2: "CUM_RET" - cumulative returns.
        Long signal (1) generated if SMA_RET (or CUM_RET) > 0.
        Short signal (-1) generated if SMA_RET (or CUM_RET) < 0.
        Shift Signals forward by one day to form executable positions.

        Args:
        closing_prices (pd.DataFrame): DataFrame with a 'Close' column.
        window_length (int): Window length
        method (str), default argument: string outlining which method we want.

        Returns:
        pd.DataFrame: DataFrame of closing prices, SMA (or Cum),
        trading positions (1 or -1) and log returns, indexed by date.
        """
        # access closing prices
        data = self.closing_prices.copy()
        # create column of log returns
        data['Log Returns'] = \
            np.log(data['Close']/data['Close'].shift(1))

        # applying simple moving average method
        if method == "SMA_RET":
            data["SMA_RET"] = \
                data["Log Returns"].rolling(window_length).mean()
            data['Positions'] = np.where(
                data['SMA_RET'] > 0, 1, -1)
            data.loc[data['SMA_RET'].isna(), 'Positions'] = 1
            data['Positions'] = data['Positions'].shift(1)

        # applying moving cumulative returns method
        elif method == "CUM_RET":
            data["CUM_RET"] = \
                data["Log Returns"].rolling(window_length).sum()
            data["Positions"] = np.where(
                data['CUM_RET'] > 0, 1, -1)
            
            data.loc[data['CUM_RET'].isna(), 'Positions'] = 1
            data["Positions"] = data["Positions"].shift(1)
            data['Positions'].iloc[0] = 1

        else:
            raise ValueError(f'Your method, {method}, is unknown.')

        # add new dataframe to self.strategy_df_dict
        self.strategy_df_dict['momentum_strategy'] = data

        return data

    def mean_reversion_strategy(self, SMA_length, k, trend='Linear'):
        """
        Generate mean reversion trading positions based on deviations
        from moving average relative to a moving threshold, which will be
        found.
        Calculate rolling SMA of closing prices and measure distance
        between price
        and SMA:
        - Short signal (-1) if distance > threshold
        - Long signal (1) if distance < -threshold
        - market neutral if within threshold.

        Args:
        closing_prices (pd.DataFrame): DataFrame with a 'Close' column.
        SMA_length (int): Window length for sma
        threshold (float): Minimum price deviation from SMA required to enter
        trade.

        Returns:
        pd.DataFrame: DataFrame of closing prices, SMA, moving price deviation,
        log returns and trading positions (1 or -1), indexed by date.
        """
        # access closing prices
        data = self.closing_prices.copy()
        prices = data['Close'].values
        dates = np.arange(len(prices))

        if trend == 'Linear':
            coeffs = np.polyfit(dates, prices, 1)  # linear fit
            trend = np.polyval(coeffs, dates)
            data['Detrended'] = prices - trend
     
        elif trend == 'Exponential':
            log_prices = np.log(prices)
            # linear fit in log-space
            coeffs = np.polyfit(dates, log_prices, 1)
            trend = np.polyval(coeffs, dates)
            data['Detrended'] = log_prices - trend
        
        elif trend == None:
            data['Detrended'] = data['Close']

        # moving threshold (std of (detrended) prices)
        data['Threshold'] = k * data['Detrended'].rolling(SMA_length).std()
        # simple moving average of (detrended) prices
        data['SMA'] = data['Detrended'].rolling(SMA_length).mean()
        # deviation from SMA
        data['Deviation'] = data['Detrended'] - data['SMA']
        # log returns of (original) prices
        data['Log Returns'] = np.log(data['Close'] / data['Close'].shift(1))
        # positions based on deviations
        data['Positions'] = np.where(
            data['Deviation'] > data['Threshold'], -1,
            np.where(data['Deviation'] < -data['Threshold'], 1, 0)
        )
        # buy-and-hold initially for warm-up period
        data.loc[data['SMA'].isna(), 'Positions'] = 1
        # shift positions by 1 for execution
        data['Positions'] = data['Positions'].shift(1)
        # store in strategy dictionary
        self.strategy_df_dict['mean_reversion_strategy'] = data

        data['Positions'].iloc[0] = 1

        # add new dataframe to self.strategy_df_dict
        self.strategy_df_dict['mean_reversion_strategy'] = data

        return data

    def backtest(self, strategy, max_drawdown=0, plot=True):
        """
        Perform a backtest of specified trading strategy against
        the market.

        Calculates cumulative returns and portfolio values under
        both chosen strategy and buy-and-hold approach. Optionally
        applies maxmimum drawdown constraint to stop trading if
        drawdown exceeds maximum drawdown, preventing further
        losses.

        Args:
        strategy (str):
             Name of strategy to backtest.
        max_drawdown (float, optional, default=0):
             Maximum tolerated drawdown.

        Returns:
        backtest_df (pd.DataFrame):
            A DataFrame containing the following columns, indexed by date:
            - 'Log Strategy Returns'
            - 'Cumulative Returns': Cumulative returns of the underlying
            asset.
            - 'Cumulative Strategy Returns': Cumulative returns under the
            chosen strategy.
            - 'Portfolio Value (no strategy)': Portfolio value under
            buy-and-hold.
            - 'Strategy Portfolio Value': Portfolio value under the
            chosen strategy,
            potentially frozen if max_drawdown is exceeded.
        """
        if strategy not in self.strategy_df_dict.keys():
            raise ValueError(
                f"{strategy} hasn't been run yet or not implemented")
        # access DataFrame produced by strategy.
        strat_df = self.strategy_df_dict[strategy]

        # initialise backtest dataframe.
        backtest_df = pd.DataFrame()

        # create required columns of backtest columns.
        backtest_df['Cumulative Returns'] = \
            np.exp(strat_df['Log Returns'].cumsum()) - 1
        backtest_df['Cumulative Strategy Returns'] = \
            np.exp(
                (strat_df['Log Returns'] * strat_df['Positions']).cumsum()
            ) - 1
        backtest_df['Portfolio Value (no strategy)'] = \
            (backtest_df['Cumulative Returns'] + 1) * self.initial_capital
        backtest_df['Strategy Portfolio Value'] = \
            ((backtest_df['Cumulative Strategy Returns'] + 1)
             ) * self.initial_capital
        
        # drawdown
        portfolio_value = backtest_df["Strategy Portfolio Value"]
        portfolio_value_max = portfolio_value.cummax()
        drawdown = \
            (portfolio_value - portfolio_value_max) / portfolio_value_max
        backtest_df['drawdown'] = drawdown
        # Apply maximum drawdown constraint (optionally).
        if max_drawdown:
            stop_index = \
                drawdown[drawdown < -max_drawdown].first_valid_index()
            if stop_index:
                # freeze portfolio values once.
                # the current drawdown has exceeded maximum drawdown.
                backtest_df.loc[stop_index:, 'Cumulative Strategy Returns'] = 0
                backtest_df.loc[stop_index:, 'Strategy Portfolio Value'] = \
                    backtest_df.loc[stop_index, 'Strategy Portfolio Value']

        # Line plots for buy-and-hold portfolio and strategy portfolio value
        # on same axes.
        if plot:
            plt.figure(figsize=(12, 6))
            plt.plot(backtest_df.index, backtest_df['Portfolio Value (no strategy)'],
                    label='Buy & Hold', color='blue')
            plt.plot(backtest_df.index, backtest_df['Strategy Portfolio Value'],
                    label=f'{strategy}', color='green')
            plt.title(f"Buy-and-hold vs {strategy} Portfolio values")
            plt.xlabel('Date')
            plt.ylabel('Portfolio Value')
            plt.grid(True)
            plt.legend()
            plt.show()

        backtest_df['Log Strategy Returns'] = \
            strat_df['Log Returns'] * strat_df['Positions']

        self.backtest_df_dict[strategy] = backtest_df

        return backtest_df

    def performance_metrics(self, strategy):
        """
        Finds performance metrics for given trading strategy.

        Args:
        strategy (str):
             Name of strategy whose performance metrics
             to be calculated.

         Returns:
             performance_metrics (dict):
             Dictionary with key performance indicators:
                - 'Total Return': Total strategy return over the period.
                - 'CAGR': Compound Annual Growth Rate.
                - 'Annualized Volatility': Standard deviation of returns
                   annualized.
                - 'Sharpe Ratio': Risk-adjusted return assuming risk-free rate
                   = 0.
                - 'Max Drawdown': Maximum observed drawdown.
        """

        if strategy not in self.backtest_df_dict.keys():
            raise ValueError(
                f"{strategy} hasn't been backtested yet or not implemented")
        backtest_df = self.backtest_df_dict[strategy]

        # Total return
        n = len(backtest_df)
        total_return = backtest_df['Cumulative Strategy Returns'].iloc[-1]

        # Compound Annual Growth Rate (CAGR)
        CAGR = (1 + total_return) ** (252 / n) - 1

        # Annualised Volatility
        annualised_volatility = \
            backtest_df['Log Strategy Returns'].std() * np.sqrt(252)

        # Sharpe Ratio
        sharpe_ratio = CAGR/annualised_volatility

        # Maximum Drawdown
        cum_returns = backtest_df["Cumulative Strategy Returns"]
        cum_returns_cummax = cum_returns.cummax()
        drawdown = (cum_returns - cum_returns_cummax) / cum_returns_cummax
        max_drawdown = drawdown.min()

        performance_metrics = {
            'Total Return': total_return,
            'CAGR': CAGR,
            'Annualised Volatility': annualised_volatility,
            'Sharpe Ratio': sharpe_ratio,
            'Max Drawdown': max_drawdown
        }
        return performance_metrics