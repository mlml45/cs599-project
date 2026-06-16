from typing import Annotated, Dict
from .reddit_utils import fetch_top_from_category
from .yfin_utils import *
from .stockstats_utils import *
from .googlenews_utils import *
from .finnhub_utils import get_data_in_range
from dateutil.relativedelta import relativedelta
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
import pandas as pd
from tqdm import tqdm
import yfinance as yf
from openai import OpenAI
from .config import get_config, set_config, DATA_DIR


def get_finnhub_news(
    ticker: Annotated[
        str,
        "Search query of a company's, e.g. 'AAPL, TSM, etc.",
    ],
    curr_date: Annotated[str, "Current date in yyyy-mm-dd format"],
    look_back_days: Annotated[int, "how many days to look back"],
):
    """
    Retrieve news about a company within a time frame

    Args
        ticker (str): ticker for the company you are interested in
        start_date (str): Start date in yyyy-mm-dd format
        end_date (str): End date in yyyy-mm-dd format
    Returns
        str: dataframe containing the news of the company in the time frame

    """

    start_date = datetime.strptime(curr_date, "%Y-%m-%d")
    before = start_date - relativedelta(days=look_back_days)
    before = before.strftime("%Y-%m-%d")

    result = get_data_in_range(ticker, before, curr_date, "news_data", DATA_DIR)

    if len(result) == 0:
        return ""

    combined_result = ""
    for day, data in result.items():
        if len(data) == 0:
            continue
        for entry in data:
            current_news = (
                "### " + entry["headline"] + f" ({day})" + "\n" + entry["summary"]
            )
            combined_result += current_news + "\n\n"

    return f"## {ticker} News, from {before} to {curr_date}:\n" + str(combined_result)


def get_finnhub_company_insider_sentiment(
    ticker: Annotated[str, "ticker symbol for the company"],
    curr_date: Annotated[
        str,
        "current date of you are trading at, yyyy-mm-dd",
    ],
    look_back_days: Annotated[int, "number of days to look back"],
):
    """
    Retrieve insider sentiment about a company (retrieved from public SEC information) for the past 15 days
    Args:
        ticker (str): ticker symbol of the company
        curr_date (str): current date you are trading on, yyyy-mm-dd
    Returns:
        str: a report of the sentiment in the past 15 days starting at curr_date
    """

    date_obj = datetime.strptime(curr_date, "%Y-%m-%d")
    before = date_obj - relativedelta(days=look_back_days)
    before = before.strftime("%Y-%m-%d")

    data = get_data_in_range(ticker, before, curr_date, "insider_senti", DATA_DIR)

    if len(data) == 0:
        return ""

    result_str = ""
    seen_dicts = []
    for date, senti_list in data.items():
        for entry in senti_list:
            if entry not in seen_dicts:
                result_str += f"### {entry['year']}-{entry['month']}:\nChange: {entry['change']}\nMonthly Share Purchase Ratio: {entry['mspr']}\n\n"
                seen_dicts.append(entry)

    return (
        f"## {ticker} Insider Sentiment Data for {before} to {curr_date}:\n"
        + result_str
        + "The change field refers to the net buying/selling from all insiders' transactions. The mspr field refers to monthly share purchase ratio."
    )


def get_finnhub_company_insider_transactions(
    ticker: Annotated[str, "ticker symbol"],
    curr_date: Annotated[
        str,
        "current date you are trading at, yyyy-mm-dd",
    ],
    look_back_days: Annotated[int, "how many days to look back"],
):
    """
    Retrieve insider transcaction information about a company (retrieved from public SEC information) for the past 15 days
    Args:
        ticker (str): ticker symbol of the company
        curr_date (str): current date you are trading at, yyyy-mm-dd
    Returns:
        str: a report of the company's insider transaction/trading informtaion in the past 15 days
    """

    date_obj = datetime.strptime(curr_date, "%Y-%m-%d")
    before = date_obj - relativedelta(days=look_back_days)
    before = before.strftime("%Y-%m-%d")

    data = get_data_in_range(ticker, before, curr_date, "insider_trans", DATA_DIR)

    if len(data) == 0:
        return ""

    result_str = ""

    seen_dicts = []
    for date, senti_list in data.items():
        for entry in senti_list:
            if entry not in seen_dicts:
                result_str += f"### Filing Date: {entry['filingDate']}, {entry['name']}:\nChange:{entry['change']}\nShares: {entry['share']}\nTransaction Price: {entry['transactionPrice']}\nTransaction Code: {entry['transactionCode']}\n\n"
                seen_dicts.append(entry)

    return (
        f"## {ticker} insider transactions from {before} to {curr_date}:\n"
        + result_str
        + "The change field reflects the variation in share count—here a negative number indicates a reduction in holdings—while share specifies the total number of shares involved. The transactionPrice denotes the per-share price at which the trade was executed, and transactionDate marks when the transaction occurred. The name field identifies the insider making the trade, and transactionCode (e.g., S for sale) clarifies the nature of the transaction. FilingDate records when the transaction was officially reported, and the unique id links to the specific SEC filing, as indicated by the source. Additionally, the symbol ties the transaction to a particular company, isDerivative flags whether the trade involves derivative securities, and currency notes the currency context of the transaction."
    )


def get_simfin_balance_sheet(
    ticker: Annotated[str, "ticker symbol"],
    freq: Annotated[
        str,
        "reporting frequency of the company's financial history: annual / quarterly",
    ],
    curr_date: Annotated[str, "current date you are trading at, yyyy-mm-dd"],
):
    data_path = os.path.join(
        DATA_DIR,
        "fundamental_data",
        "simfin_data_all",
        "balance_sheet",
        "companies",
        "us",
        f"us-balance-{freq}.csv",
    )
    if not os.path.isfile(data_path):
        return "抱歉，暂无该公司的资产负债表数据。"
    df = pd.read_csv(data_path, sep=";")

    # Convert date strings to datetime objects and remove any time components
    df["Report Date"] = pd.to_datetime(df["Report Date"], utc=True).dt.normalize()
    df["Publish Date"] = pd.to_datetime(df["Publish Date"], utc=True).dt.normalize()

    # Convert the current date to datetime and normalize
    curr_date_dt = pd.to_datetime(curr_date, utc=True).normalize()

    # Filter the DataFrame for the given ticker and for reports that were published on or before the current date
    filtered_df = df[(df["Ticker"] == ticker) & (df["Publish Date"] <= curr_date_dt)]

    # Check if there are any available reports; if not, return a notification
    if filtered_df.empty:
        print("No balance sheet available before the given current date.")
        return ""

    # Get the most recent balance sheet by selecting the row with the latest Publish Date
    latest_balance_sheet = filtered_df.loc[filtered_df["Publish Date"].idxmax()]

    # drop the SimFinID column
    latest_balance_sheet = latest_balance_sheet.drop("SimFinId")

    return (
        f"## {freq} balance sheet for {ticker} released on {str(latest_balance_sheet['Publish Date'])[0:10]}: \n"
        + str(latest_balance_sheet)
        + "\n\nThis includes metadata like reporting dates and currency, share details, and a breakdown of assets, liabilities, and equity. Assets are grouped as current (liquid items like cash and receivables) and noncurrent (long-term investments and property). Liabilities are split between short-term obligations and long-term debts, while equity reflects shareholder funds such as paid-in capital and retained earnings. Together, these components ensure that total assets equal the sum of liabilities and equity."
    )


def get_simfin_cashflow(
    ticker: Annotated[str, "ticker symbol"],
    freq: Annotated[
        str,
        "reporting frequency of the company's financial history: annual / quarterly",
    ],
    curr_date: Annotated[str, "current date you are trading at, yyyy-mm-dd"],
):
    data_path = os.path.join(
        DATA_DIR,
        "fundamental_data",
        "simfin_data_all",
        "cash_flow",
        "companies",
        "us",
        f"us-cashflow-{freq}.csv",
    )
    if not os.path.isfile(data_path):
        return "抱歉，暂无该公司的现金流量表数据。"
    df = pd.read_csv(data_path, sep=";")

    # Convert date strings to datetime objects and remove any time components
    df["Report Date"] = pd.to_datetime(df["Report Date"], utc=True).dt.normalize()
    df["Publish Date"] = pd.to_datetime(df["Publish Date"], utc=True).dt.normalize()

    # Convert the current date to datetime and normalize
    curr_date_dt = pd.to_datetime(curr_date, utc=True).normalize()

    # Filter the DataFrame for the given ticker and for reports that were published on or before the current date
    filtered_df = df[(df["Ticker"] == ticker) & (df["Publish Date"] <= curr_date_dt)]

    # Check if there are any available reports; if not, return a notification
    if filtered_df.empty:
        print("No cash flow statement available before the given current date.")
        return ""

    # Get the most recent cash flow statement by selecting the row with the latest Publish Date
    latest_cash_flow = filtered_df.loc[filtered_df["Publish Date"].idxmax()]

    # drop the SimFinID column
    latest_cash_flow = latest_cash_flow.drop("SimFinId")

    return (
        f"## {freq} cash flow statement for {ticker} released on {str(latest_cash_flow['Publish Date'])[0:10]}: \n"
        + str(latest_cash_flow)
        + "\n\nThis includes metadata like reporting dates and currency, share details, and a breakdown of cash movements. Operating activities show cash generated from core business operations, including net income adjustments for non-cash items and working capital changes. Investing activities cover asset acquisitions/disposals and investments. Financing activities include debt transactions, equity issuances/repurchases, and dividend payments. The net change in cash represents the overall increase or decrease in the company's cash position during the reporting period."
    )


def get_simfin_income_statements(
    ticker: Annotated[str, "ticker symbol"],
    freq: Annotated[
        str,
        "reporting frequency of the company's financial history: annual / quarterly",
    ],
    curr_date: Annotated[str, "current date you are trading at, yyyy-mm-dd"],
):
    data_path = os.path.join(
        DATA_DIR,
        "fundamental_data",
        "simfin_data_all",
        "income_statements",
        "companies",
        "us",
        f"us-income-{freq}.csv",
    )
    if not os.path.isfile(data_path):
        return "抱歉，暂无该公司的利润表数据。"
    df = pd.read_csv(data_path, sep=";")

    # Convert date strings to datetime objects and remove any time components
    df["Report Date"] = pd.to_datetime(df["Report Date"], utc=True).dt.normalize()
    df["Publish Date"] = pd.to_datetime(df["Publish Date"], utc=True).dt.normalize()

    # Convert the current date to datetime and normalize
    curr_date_dt = pd.to_datetime(curr_date, utc=True).normalize()

    # Filter the DataFrame for the given ticker and for reports that were published on or before the current date
    filtered_df = df[(df["Ticker"] == ticker) & (df["Publish Date"] <= curr_date_dt)]

    # Check if there are any available reports; if not, return a notification
    if filtered_df.empty:
        print("No income statement available before the given current date.")
        return ""

    # Get the most recent income statement by selecting the row with the latest Publish Date
    latest_income = filtered_df.loc[filtered_df["Publish Date"].idxmax()]

    # drop the SimFinID column
    latest_income = latest_income.drop("SimFinId")

    return (
        f"## {freq} income statement for {ticker} released on {str(latest_income['Publish Date'])[0:10]}: \n"
        + str(latest_income)
        + "\n\nThis includes metadata like reporting dates and currency, share details, and a comprehensive breakdown of the company's financial performance. Starting with Revenue, it shows Cost of Revenue and resulting Gross Profit. Operating Expenses are detailed, including SG&A, R&D, and Depreciation. The statement then shows Operating Income, followed by non-operating items and Interest Expense, leading to Pretax Income. After accounting for Income Tax and any Extraordinary items, it concludes with Net Income, representing the company's bottom-line profit or loss for the period."
    )


def get_google_news(
    query: Annotated[str, "Query to search with"],
    curr_date: Annotated[str, "Curr date in yyyy-mm-dd format"],
    look_back_days: Annotated[int, "how many days to look back"],
) -> str:
    query = query.replace(" ", "+")

    start_date = datetime.strptime(curr_date, "%Y-%m-%d")
    before = start_date - relativedelta(days=look_back_days)
    before = before.strftime("%Y-%m-%d")

    news_results = getNewsData(query, before, curr_date)

    news_str = ""

    for news in news_results:
        news_str += (
            f"### {news['title']} (source: {news['source']}) \n\n{news['snippet']}\n\n"
        )

    if len(news_results) == 0:
        return ""

    return f"## {query} Google News, from {before} to {curr_date}:\n\n{news_str}"


def get_reddit_global_news(
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    look_back_days: Annotated[int, "how many days to look back"],
    max_limit_per_day: Annotated[int, "Maximum number of news per day"],
) -> str:
    """
    Retrieve the latest top reddit news
    Args:
        start_date: Start date in yyyy-mm-dd format
        end_date: End date in yyyy-mm-dd format
    Returns:
        str: A formatted dataframe containing the latest news articles posts on reddit and meta information in these columns: "created_utc", "id", "title", "selftext", "score", "num_comments", "url"
    """

    start_date = datetime.strptime(start_date, "%Y-%m-%d")
    before = start_date - relativedelta(days=look_back_days)
    before = before.strftime("%Y-%m-%d")

    posts = []
    # iterate from start_date to end_date
    curr_date = datetime.strptime(before, "%Y-%m-%d")

    total_iterations = (start_date - curr_date).days + 1
    pbar = tqdm(desc=f"Getting Global News on {start_date}", total=total_iterations)

    while curr_date <= start_date:
        curr_date_str = curr_date.strftime("%Y-%m-%d")
        fetch_result = fetch_top_from_category(
            "global_news",
            curr_date_str,
            max_limit_per_day,
            data_path=os.path.join(DATA_DIR, "reddit_data"),
        )
        posts.extend(fetch_result)
        curr_date += relativedelta(days=1)
        pbar.update(1)

    pbar.close()

    if len(posts) == 0:
        return ""

    news_str = ""
    for post in posts:
        if post["content"] == "":
            news_str += f"### {post['title']}\n\n"
        else:
            news_str += f"### {post['title']}\n\n{post['content']}\n\n"

    return f"## Global News Reddit, from {before} to {curr_date}:\n{news_str}"


def get_reddit_company_news(
    ticker: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    look_back_days: Annotated[int, "how many days to look back"],
    max_limit_per_day: Annotated[int, "Maximum number of news per day"],
) -> str:
    """
    Retrieve the latest top reddit news
    Args:
        ticker: ticker symbol of the company
        start_date: Start date in yyyy-mm-dd format
        end_date: End date in yyyy-mm-dd format
    Returns:
        str: A formatted dataframe containing the latest news articles posts on reddit and meta information in these columns: "created_utc", "id", "title", "selftext", "score", "num_comments", "url"
    """

    start_date = datetime.strptime(start_date, "%Y-%m-%d")
    before = start_date - relativedelta(days=look_back_days)
    before = before.strftime("%Y-%m-%d")

    posts = []
    # iterate from start_date to end_date
    curr_date = datetime.strptime(before, "%Y-%m-%d")

    total_iterations = (start_date - curr_date).days + 1
    pbar = tqdm(
        desc=f"Getting Company News for {ticker} on {start_date}",
        total=total_iterations,
    )

    while curr_date <= start_date:
        curr_date_str = curr_date.strftime("%Y-%m-%d")
        fetch_result = fetch_top_from_category(
            "company_news",
            curr_date_str,
            max_limit_per_day,
            ticker,
            data_path=os.path.join(DATA_DIR, "reddit_data"),
        )
        posts.extend(fetch_result)
        curr_date += relativedelta(days=1)

        pbar.update(1)

    pbar.close()

    if len(posts) == 0:
        return ""

    news_str = ""
    for post in posts:
        if post["content"] == "":
            news_str += f"### {post['title']}\n\n"
        else:
            news_str += f"### {post['title']}\n\n{post['content']}\n\n"

    return f"##{ticker} News Reddit, from {before} to {curr_date}:\n\n{news_str}"


def get_stock_stats_indicators_window(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "technical indicator to get the analysis and report of"],
    curr_date: Annotated[
        str, "The current trading date you are trading on, YYYY-mm-dd"
    ],
    look_back_days: Annotated[int, "how many days to look back"],
    online: Annotated[bool, "to fetch data online or offline"],
) -> str:
    config = get_config()

    best_ind_params = {
        # Moving Averages
        "close_50_sma": (
            "50 SMA: A medium-term trend indicator. "
            "Usage: Identify trend direction and serve as dynamic support/resistance. "
            "Tips: It lags price; combine with faster indicators for timely signals."
        ),
        "close_200_sma": (
            "200 SMA: A long-term trend benchmark. "
            "Usage: Confirm overall market trend and identify golden/death cross setups. "
            "Tips: It reacts slowly; best for strategic trend confirmation rather than frequent trading entries."
        ),
        "close_10_ema": (
            "10 EMA: A responsive short-term average. "
            "Usage: Capture quick shifts in momentum and potential entry points. "
            "Tips: Prone to noise in choppy markets; use alongside longer averages for filtering false signals."
        ),
        # MACD Related
        "macd": (
            "MACD: Computes momentum via differences of EMAs. "
            "Usage: Look for crossovers and divergence as signals of trend changes. "
            "Tips: Confirm with other indicators in low-volatility or sideways markets."
        ),
        "macds": (
            "MACD Signal: An EMA smoothing of the MACD line. "
            "Usage: Use crossovers with the MACD line to trigger trades. "
            "Tips: Should be part of a broader strategy to avoid false positives."
        ),
        "macdh": (
            "MACD Histogram: Shows the gap between the MACD line and its signal. "
            "Usage: Visualize momentum strength and spot divergence early. "
            "Tips: Can be volatile; complement with additional filters in fast-moving markets."
        ),
        # Momentum Indicators
        "rsi": (
            "RSI: Measures momentum to flag overbought/oversold conditions. "
            "Usage: Apply 70/30 thresholds and watch for divergence to signal reversals. "
            "Tips: In strong trends, RSI may remain extreme; always cross-check with trend analysis."
        ),
        # Volatility Indicators
        "boll": (
            "Bollinger Middle: A 20 SMA serving as the basis for Bollinger Bands. "
            "Usage: Acts as a dynamic benchmark for price movement. "
            "Tips: Combine with the upper and lower bands to effectively spot breakouts or reversals."
        ),
        "boll_ub": (
            "Bollinger Upper Band: Typically 2 standard deviations above the middle line. "
            "Usage: Signals potential overbought conditions and breakout zones. "
            "Tips: Confirm signals with other tools; prices may ride the band in strong trends."
        ),
        "boll_lb": (
            "Bollinger Lower Band: Typically 2 standard deviations below the middle line. "
            "Usage: Indicates potential oversold conditions. "
            "Tips: Use additional analysis to avoid false reversal signals."
        ),
        "atr": (
            "ATR: Averages true range to measure volatility. "
            "Usage: Set stop-loss levels and adjust position sizes based on current market volatility. "
            "Tips: It's a reactive measure, so use it as part of a broader risk management strategy."
        ),
        # Volume-Based Indicators
        "vwma": (
            "VWMA: A moving average weighted by volume. "
            "Usage: Confirm trends by integrating price action with volume data. "
            "Tips: Watch for skewed results from volume spikes; use in combination with other volume analyses."
        ),
        "mfi": (
            "MFI: The Money Flow Index is a momentum indicator that uses both price and volume to measure buying and selling pressure. "
            "Usage: Identify overbought (>80) or oversold (<20) conditions and confirm the strength of trends or reversals. "
            "Tips: Use alongside RSI or MACD to confirm signals; divergence between price and MFI can indicate potential reversals."
        ),
    }

    indicator = indicator.lower().strip().replace(" ", "_")

    # Map common aliases to canonical names
    _indicator_aliases = {
        "ma": "close_50_sma", "sma": "close_50_sma", "ema": "close_10_ema",
        "50_sma": "close_50_sma", "200_sma": "close_200_sma", "10_ema": "close_10_ema",
        "moving_average": "close_50_sma",
        "bollinger": "boll", "bollinger_bands": "boll",
        "macd_line": "macd", "macd_signal": "macds", "macd_histogram": "macdh",
        "signal_line": "macds",
        "relative_strength_index": "rsi", "average_true_range": "atr",
        "money_flow_index": "mfi", "volume_weighted_ma": "vwma",
        "sma_50": "close_50_sma", "sma_200": "close_200_sma", "ema_10": "close_10_ema",
        "bb": "boll", "bb_upper": "boll_ub", "bb_lower": "boll_lb",
        # LLM often passes these generic names
        "volume": "vwma", "vol": "vwma", "obv": "vwma",
        "support": "boll_lb", "resistance": "boll_ub",
        "trend": "close_50_sma", "momentum": "rsi",
        "stoch": "rsi", "stochastic": "rsi",
        "adx": "atr", "cci": "mfi", "williams": "rsi",
        "all": "macd", "technical": "macd",
        "price": "close_50_sma", "chart": "close_50_sma",
    }
    indicator = _indicator_aliases.get(indicator, indicator)

    # If still not found, fuzzy match by substring
    if indicator not in best_ind_params:
        for key in best_ind_params:
            if key in indicator or indicator in key:
                indicator = key
                break

    # Final fallback: if nothing matches, use macd as default
    if indicator not in best_ind_params:
        indicator = "macd"

    end_date = curr_date
    curr_date = datetime.strptime(curr_date, "%Y-%m-%d")
    before = curr_date - relativedelta(days=look_back_days)

    # Check if using local CSV data
    use_local_data = config.get("use_local_data", False)
    local_csv_path = config.get("local_csv_path")

    if not online and use_local_data and local_csv_path:
        # Read from local CSV file
        try:
            data = pd.read_csv(local_csv_path)

            # Find date column
            date_col = None
            for col in ['Date', 'date', 'DATE', 'datetime', 'Datetime']:
                if col in data.columns:
                    date_col = col
                    break

            if date_col is None:
                return f"Error: No date column found in CSV. Available columns: {list(data.columns)}"

            # Find close price column
            close_col = None
            for col in ['Close', 'close', 'Adj Close', 'adj_close']:
                if col in data.columns:
                    close_col = col
                    break

            if close_col is None:
                return f"Error: No close price column found in CSV. Available columns: {list(data.columns)}"

            data[date_col] = pd.to_datetime(data[date_col])

            # Ensure column names are in proper case for stockstats
            rename_map = {}
            if date_col != 'Date':
                rename_map[date_col] = 'Date'
            for old, new in [('open', 'Open'), ('high', 'High'), ('low', 'Low'),
                             ('close', 'Close'), ('volume', 'Volume'),
                             ('adj close', 'Adj Close'), ('adj_close', 'Adj Close')]:
                for col in data.columns:
                    if col.lower() == old and col != new:
                        rename_map[col] = new
            if rename_map:
                data = data.rename(columns=rename_map)

            data['Date'] = data['Date'].dt.strftime("%Y-%m-%d")

            # Use stockstats to calculate the actual indicator
            from stockstats import wrap as stockstats_wrap
            df = stockstats_wrap(data)
            df[indicator]  # 触发计算

            ind_string = ""
            temp_curr = curr_date

            while temp_curr >= before:
                date_str = temp_curr.strftime("%Y-%m-%d")
                matching_rows = df[df['Date'].str.startswith(date_str)]
                if not matching_rows.empty:
                    indicator_value = matching_rows[indicator].values[0]
                    ind_string += f"{date_str}: {indicator_value}\n"

                temp_curr = temp_curr - relativedelta(days=1)

            result_str = (
                f"## {indicator} values from {before.strftime('%Y-%m-%d')} to {end_date}:\n\n"
                + ind_string
                + "\n\n"
                + best_ind_params.get(indicator, "No description available.")
            )

            return result_str

        except Exception as e:
            return f"Error reading local CSV file: {str(e)}"

    if not online:
        # read from YFin data
        data = pd.read_csv(
            os.path.join(
                DATA_DIR,
                f"market_data/price_data/{symbol}-YFin-data-2015-01-01-2025-03-25.csv",
            )
        )
        data["Date"] = pd.to_datetime(data["Date"], utc=True)
        dates_in_df = data["Date"].astype(str).str[:10]

        ind_string = ""
        while curr_date >= before:
            # only do the trading dates
            if curr_date.strftime("%Y-%m-%d") in dates_in_df.values:
                indicator_value = get_stockstats_indicator(
                    symbol, indicator, curr_date.strftime("%Y-%m-%d"), online
                )

                ind_string += f"{curr_date.strftime('%Y-%m-%d')}: {indicator_value}\n"

            curr_date = curr_date - relativedelta(days=1)
    else:
        # online gathering
        ind_string = ""
        while curr_date >= before:
            indicator_value = get_stockstats_indicator(
                symbol, indicator, curr_date.strftime("%Y-%m-%d"), online
            )

            ind_string += f"{curr_date.strftime('%Y-%m-%d')}: {indicator_value}\n"

            curr_date = curr_date - relativedelta(days=1)

    result_str = (
        f"## {indicator} values from {before.strftime('%Y-%m-%d')} to {end_date}:\n\n"
        + ind_string
        + "\n\n"
        + best_ind_params.get(indicator, "No description available.")
    )

    return result_str


def get_stockstats_indicator(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "technical indicator to get the analysis and report of"],
    curr_date: Annotated[
        str, "The current trading date you are trading on, YYYY-mm-dd"
    ],
    online: Annotated[bool, "to fetch data online or offline"],
) -> str:
    config = get_config()

    curr_date = datetime.strptime(curr_date, "%Y-%m-%d")
    curr_date = curr_date.strftime("%Y-%m-%d")

    # Check if using local CSV data
    use_local_data = config.get("use_local_data", False)
    local_csv_path = config.get("local_csv_path")

    if not online and use_local_data and local_csv_path:
        try:
            from stockstats import wrap as stockstats_wrap

            data = pd.read_csv(local_csv_path)

            # Find date column
            date_col = None
            for col in ['Date', 'date', 'DATE', 'datetime', 'Datetime']:
                if col in data.columns:
                    date_col = col
                    break

            # Find close price column
            close_col = None
            for col in ['Close', 'close', 'Adj Close', 'adj_close']:
                if col in data.columns:
                    close_col = col
                    break

            if date_col is None or close_col is None:
                return "N/A"

            # Ensure column names are in proper case for stockstats
            rename_map = {}
            if date_col != 'Date':
                rename_map[date_col] = 'Date'
            for old, new in [('open', 'Open'), ('high', 'High'), ('low', 'Low'),
                             ('close', 'Close'), ('volume', 'Volume'),
                             ('adj close', 'Adj Close'), ('adj_close', 'Adj Close')]:
                for col in data.columns:
                    if col.lower() == old and col != new:
                        rename_map[col] = new
            if rename_map:
                data = data.rename(columns=rename_map)

            data['Date'] = pd.to_datetime(data['Date'])
            data['Date'] = data['Date'].dt.strftime("%Y-%m-%d")

            df = stockstats_wrap(data)
            df[indicator]  # 触发 stockstats 计算指标
            matching_rows = df[df['Date'].str.startswith(curr_date)]

            if not matching_rows.empty:
                indicator_value = matching_rows[indicator].values[0]
                return str(indicator_value)
            else:
                return "N/A"

        except Exception as e:
            return f"Error: {str(e)}"

    try:
        indicator_value = StockstatsUtils.get_stock_stats(
            symbol,
            indicator,
            curr_date,
            os.path.join(DATA_DIR, "market_data", "price_data"),
            online=online,
        )
    except Exception as e:
        print(
            f"Error getting stockstats indicator data for indicator {indicator} on {curr_date}: {e}"
        )
        return ""

    return str(indicator_value)


def get_YFin_data_window(
    symbol: Annotated[str, "ticker symbol of the company"],
    curr_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    look_back_days: Annotated[int, "how many days to look back"],
) -> str:
    config = get_config()

    # calculate past days
    date_obj = datetime.strptime(curr_date, "%Y-%m-%d")
    before = date_obj - relativedelta(days=look_back_days)
    start_date = before.strftime("%Y-%m-%d")

    # Check if using local CSV data
    use_local_data = config.get("use_local_data", False)
    local_csv_path = config.get("local_csv_path")

    if use_local_data and local_csv_path:
        try:
            # Read from local CSV file
            data = pd.read_csv(local_csv_path)

            # Find date column
            date_col = None
            for col in ['Date', 'date', 'DATE', 'datetime', 'Datetime']:
                if col in data.columns:
                    date_col = col
                    break

            if date_col is None:
                return f"Error: No date column found in CSV. Available columns: {list(data.columns)}"

            # Convert date column and extract date only
            data[date_col] = pd.to_datetime(data[date_col])
            data["DateOnly"] = data[date_col].dt.strftime("%Y-%m-%d")

            # Filter data between the start and end dates (inclusive)
            filtered_data = data[
                (data["DateOnly"] >= start_date) & (data["DateOnly"] <= curr_date)
            ]

            # Drop temporary column
            filtered_data = filtered_data.drop("DateOnly", axis=1)

            # Set pandas display options to show the full DataFrame
            with pd.option_context(
                "display.max_rows", None, "display.max_columns", None, "display.width", None
            ):
                df_string = filtered_data.to_string()

            return (
                f"## Raw Market Data for {symbol} from {start_date} to {curr_date}:\n\n"
                + df_string
            )

        except Exception as e:
            return f"Error reading local CSV file: {str(e)}"

    # Default: read from DATA_DIR (original behavior)
    data = pd.read_csv(
        os.path.join(
            DATA_DIR,
            f"market_data/price_data/{symbol}-YFin-data-2015-01-01-2025-03-25.csv",
        )
    )

    # Extract just the date part for comparison
    data["DateOnly"] = data["Date"].str[:10]

    # Filter data between the start and end dates (inclusive)
    filtered_data = data[
        (data["DateOnly"] >= start_date) & (data["DateOnly"] <= curr_date)
    ]

    # Drop the temporary column we created
    filtered_data = filtered_data.drop("DateOnly", axis=1)

    # Set pandas display options to show the full DataFrame
    with pd.option_context(
        "display.max_rows", None, "display.max_columns", None, "display.width", None
    ):
        df_string = filtered_data.to_string()

    return (
        f"## Raw Market Data for {symbol} from {start_date} to {curr_date}:\n\n"
        + df_string
    )


def get_YFin_data_online(
    symbol: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
):

    datetime.strptime(start_date, "%Y-%m-%d")
    datetime.strptime(end_date, "%Y-%m-%d")

    # Create ticker object
    ticker = yf.Ticker(symbol.upper())

    # Fetch historical data for the specified date range
    data = ticker.history(start=start_date, end=end_date)

    # Check if data is empty
    if data.empty:
        return (
            f"No data found for symbol '{symbol}' between {start_date} and {end_date}"
        )

    # Remove timezone info from index for cleaner output
    if data.index.tz is not None:
        data.index = data.index.tz_localize(None)

    # Round numerical values to 2 decimal places for cleaner display
    numeric_columns = ["Open", "High", "Low", "Close", "Adj Close"]
    for col in numeric_columns:
        if col in data.columns:
            data[col] = data[col].round(2)

    # Convert DataFrame to CSV string
    csv_string = data.to_csv()

    # Add header information
    header = f"# Stock data for {symbol.upper()} from {start_date} to {end_date}\n"
    header += f"# Total records: {len(data)}\n"
    header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

    return header + csv_string


def get_YFin_data(
    symbol: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    config = get_config()

    # Check if using local CSV data
    if config.get("use_local_data", False) and config.get("local_csv_path"):
        csv_path = config["local_csv_path"]

        try:
            # Read from local CSV file
            data = pd.read_csv(csv_path)

            # Find date column
            date_col = None
            for col in ['Date', 'date', 'DATE', 'datetime', 'Datetime']:
                if col in data.columns:
                    date_col = col
                    break

            if date_col is None:
                return f"Error: No date column found in CSV. Available columns: {list(data.columns)}"

            # Convert date column and extract date only
            data[date_col] = pd.to_datetime(data[date_col])
            data["DateOnly"] = data[date_col].dt.strftime("%Y-%m-%d")

            # Filter data between the start and end dates (inclusive)
            filtered_data = data[
                (data["DateOnly"] >= start_date) & (data["DateOnly"] <= end_date)
            ]

            # Drop temporary column
            filtered_data = filtered_data.drop("DateOnly", axis=1)
            filtered_data = filtered_data.reset_index(drop=True)

            return filtered_data

        except Exception as e:
            return f"Error reading local CSV file: {str(e)}"

    # Default: read from DATA_DIR (original behavior)
    data = pd.read_csv(
        os.path.join(
            DATA_DIR,
            f"market_data/price_data/{symbol}-YFin-data-2015-01-01-2025-03-25.csv",
        )
    )

    if end_date > "2025-03-25":
        raise Exception(
            f"Get_YFin_Data: {end_date} is outside of the data range of 2015-01-01 to 2025-03-25"
        )

    # Extract just the date part for comparison
    data["DateOnly"] = data["Date"].str[:10]

    # Filter data between the start and end dates (inclusive)
    filtered_data = data[
        (data["DateOnly"] >= start_date) & (data["DateOnly"] <= end_date)
    ]

    # Drop the temporary column we created
    filtered_data = filtered_data.drop("DateOnly", axis=1)

    # remove the index from the dataframe
    filtered_data = filtered_data.reset_index(drop=True)

    return filtered_data


def get_stock_news_openai(ticker, curr_date):
    config = get_config()
    client = OpenAI(base_url=config["backend_url"])

    response = client.responses.create(
        model=config["quick_think_llm"],
        input=[
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"Can you search Social Media for {ticker} from 7 days before {curr_date} to {curr_date}? Make sure you only get the data posted during that period.",
                    }
                ],
            }
        ],
        text={"format": {"type": "text"}},
        reasoning={},
        tools=[
            {
                "type": "web_search_preview",
                "user_location": {"type": "approximate"},
                "search_context_size": "low",
            }
        ],
        temperature=1,
        max_output_tokens=4096,
        top_p=1,
        store=True,
    )

    return response.output[1].content[0].text


def get_global_news_openai(curr_date):
    config = get_config()
    client = OpenAI(base_url=config["backend_url"])

    response = client.responses.create(
        model=config["quick_think_llm"],
        input=[
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"Can you search global or macroeconomics news from 7 days before {curr_date} to {curr_date} that would be informative for trading purposes? Make sure you only get the data posted during that period.",
                    }
                ],
            }
        ],
        text={"format": {"type": "text"}},
        reasoning={},
        tools=[
            {
                "type": "web_search_preview",
                "user_location": {"type": "approximate"},
                "search_context_size": "low",
            }
        ],
        temperature=1,
        max_output_tokens=4096,
        top_p=1,
        store=True,
    )

    return response.output[1].content[0].text


def get_fundamentals_openai(ticker, curr_date):
    config = get_config()
    client = OpenAI(base_url=config["backend_url"])

    response = client.responses.create(
        model=config["quick_think_llm"],
        input=[
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"Can you search Fundamental for discussions on {ticker} during of the month before {curr_date} to the month of {curr_date}. Make sure you only get the data posted during that period. List as a table, with PE/PS/Cash flow/ etc",
                    }
                ],
            }
        ],
        text={"format": {"type": "text"}},
        reasoning={},
        tools=[
            {
                "type": "web_search_preview",
                "user_location": {"type": "approximate"},
                "search_context_size": "low",
            }
        ],
        temperature=1,
        max_output_tokens=4096,
        top_p=1,
        store=True,
    )

    return response.output[1].content[0].text


# ==================== Local CSV Data Functions ====================

def get_local_csv_data(
    symbol: Annotated[str, "ticker symbol of the company"],
    curr_date: Annotated[str, "Current date in yyyy-mm-dd format"],
    look_back_days: Annotated[int, "how many days to look back"],
    csv_path: Annotated[str, "Path to the local CSV file"] = None,
) -> str:
    """
    Retrieve stock data from a local CSV file within a time frame.

    Args:
        symbol (str): ticker symbol of the company
        curr_date (str): Current date in yyyy-mm-dd format
        look_back_days (int): Number of days to look back
        csv_path (str): Path to the local CSV file

    Returns:
        str: DataFrame string containing the stock data in the time frame
    """
    config = get_config()

    # Use provided csv_path or get from config
    if csv_path is None:
        csv_path = config.get("local_csv_path")

    if csv_path is None:
        return "Error: No CSV path provided"

    # Calculate date range
    date_obj = datetime.strptime(curr_date, "%Y-%m-%d")
    before = date_obj - relativedelta(days=look_back_days)
    start_date = before.strftime("%Y-%m-%d")

    try:
        # Read CSV file
        data = pd.read_csv(csv_path)

        # Find date column
        date_col = None
        for col in ['Date', 'date', 'DATE', 'datetime', 'Datetime', 'timestamp']:
            if col in data.columns:
                date_col = col
                break

        if date_col is None:
            return f"Error: No date column found in CSV. Available columns: {list(data.columns)}"

        # Convert date column to datetime
        data[date_col] = pd.to_datetime(data[date_col])

        # Extract date only for comparison
        data['DateOnly'] = data[date_col].dt.strftime("%Y-%m-%d")

        # Filter data within date range
        filtered_data = data[
            (data['DateOnly'] >= start_date) & (data['DateOnly'] <= curr_date)
        ]

        # Drop temporary column
        filtered_data = filtered_data.drop('DateOnly', axis=1)

        if filtered_data.empty:
            return f"No data found for {symbol} from {start_date} to {curr_date}"

        # Reset index
        filtered_data = filtered_data.reset_index(drop=True)

        # Format output
        with pd.option_context(
            "display.max_rows", None, "display.max_columns", None, "display.width", None
        ):
            df_string = filtered_data.to_string()

        return f"## Local CSV Data for {symbol} from {start_date} to {curr_date}:\n\n{df_string}"

    except FileNotFoundError:
        return f"Error: CSV file not found at {csv_path}"
    except Exception as e:
        return f"Error reading CSV file: {str(e)}"


def get_local_csv_technical_indicators(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "technical indicator to calculate (sma, ema, rsi, macd)"],
    curr_date: Annotated[str, "Current date in yyyy-mm-dd format"],
    look_back_days: Annotated[int, "how many days to look back"],
    csv_path: Annotated[str, "Path to the local CSV file"] = None,
) -> str:
    """
    Calculate technical indicators from a local CSV file.

    Args:
        symbol (str): ticker symbol of the company
        indicator (str): technical indicator (sma, ema, rsi, macd)
        curr_date (str): Current date in yyyy-mm-dd format
        look_back_days (int): Number of days to look back
        csv_path (str): Path to the local CSV file

    Returns:
        str: Technical indicator values for the time frame
    """
    config = get_config()

    # Use provided csv_path or get from config
    if csv_path is None:
        csv_path = config.get("local_csv_path")

    if csv_path is None:
        return "Error: No CSV path provided"

    # Calculate date range
    date_obj = datetime.strptime(curr_date, "%Y-%m-%d")
    before = date_obj - relativedelta(days=look_back_days)
    start_date = before.strftime("%Y-%m-%d")

    try:
        # Read CSV file
        data = pd.read_csv(csv_path)

        # Find date and price columns
        date_col = None
        close_col = None

        for col in ['Date', 'date', 'DATE', 'datetime', 'Datetime']:
            if col in data.columns:
                date_col = col
                break

        for col in ['Close', 'close', 'Adj Close', 'adj_close']:
            if col in data.columns:
                close_col = col
                break

        if date_col is None or close_col is None:
            return f"Error: Required columns not found. Date col: {date_col}, Close col: {close_col}"

        # Convert date column and filter
        data[date_col] = pd.to_datetime(data[date_col])
        data['DateOnly'] = data[date_col].dt.strftime("%Y-%m-%d")

        filtered_data = data[
            (data['DateOnly'] >= start_date) & (data['DateOnly'] <= curr_date)
        ].copy()

        if filtered_data.empty:
            return f"No data found for {symbol} from {start_date} to {curr_date}"

        # Calculate indicator based on type
        indicator = indicator.lower()
        result_str = f"## {indicator.upper()} for {symbol} from {start_date} to {curr_date}:\n\n"

        if indicator in ['sma', 'moving_average', 'ma']:
            # Simple Moving Average
            period = min(20, len(filtered_data))
            filtered_data['SMA_20'] = filtered_data[close_col].rolling(window=period).mean()
            result_str += f"### {period}-day Simple Moving Average:\n"
            for idx, row in filtered_data.iterrows():
                if pd.notna(row['SMA_20']):
                    result_str += f"{row['DateOnly']}: {row['SMA_20']:.2f}\n"

        elif indicator == 'ema':
            # Exponential Moving Average
            period = min(20, len(filtered_data))
            filtered_data['EMA_20'] = filtered_data[close_col].ewm(span=period, adjust=False).mean()
            result_str += f"### {period}-day Exponential Moving Average:\n"
            for idx, row in filtered_data.iterrows():
                result_str += f"{row['DateOnly']}: {row['EMA_20']:.2f}\n"

        elif indicator == 'rsi':
            # Relative Strength Index
            delta = filtered_data[close_col].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            filtered_data['RSI'] = 100 - (100 / (1 + rs))
            result_str += "### 14-day Relative Strength Index:\n"
            for idx, row in filtered_data.iterrows():
                if pd.notna(row['RSI']):
                    result_str += f"{row['DateOnly']}: {row['RSI']:.2f}\n"

        elif indicator == 'macd':
            # MACD
            ema_12 = filtered_data[close_col].ewm(span=12, adjust=False).mean()
            ema_26 = filtered_data[close_col].ewm(span=26, adjust=False).mean()
            filtered_data['MACD'] = ema_12 - ema_26
            filtered_data['Signal'] = filtered_data['MACD'].ewm(span=9, adjust=False).mean()
            result_str += "### MACD Indicator:\n"
            result_str += "Date | MACD | Signal | Histogram\n"
            for idx, row in filtered_data.iterrows():
                if pd.notna(row['MACD']) and pd.notna(row['Signal']):
                    hist = row['MACD'] - row['Signal']
                    result_str += f"{row['DateOnly']}: MACD={row['MACD']:.2f}, Signal={row['Signal']:.2f}, Histogram={hist:.2f}\n"

        else:
            # Default: return price data with basic stats
            result_str += "### Price Data:\n"
            for idx, row in filtered_data.iterrows():
                result_str += f"{row['DateOnly']}: Close={row[close_col]:.2f}\n"

        return result_str

    except Exception as e:
        return f"Error calculating indicators: {str(e)}"


def get_available_dates_from_local_csv(
    csv_path: Annotated[str, "Path to the local CSV file"] = None,
) -> str:
    """
    Get list of available dates from a local CSV file.

    Args:
        csv_path (str): Path to the local CSV file

    Returns:
        str: List of available dates in the CSV file
    """
    config = get_config()

    if csv_path is None:
        csv_path = config.get("local_csv_path")

    if csv_path is None:
        return "Error: No CSV path provided"

    try:
        data = pd.read_csv(csv_path)

        # Find date column
        date_col = None
        for col in ['Date', 'date', 'DATE', 'datetime', 'Datetime']:
            if col in data.columns:
                date_col = col
                break

        if date_col is None:
            return f"Error: No date column found. Available columns: {list(data.columns)}"

        data[date_col] = pd.to_datetime(data[date_col])
        dates = sorted(data[date_col].dt.strftime("%Y-%m-%d").unique().tolist())

        min_date = dates[0] if dates else "N/A"
        max_date = dates[-1] if dates else "N/A"
        total_days = len(dates)

        result = f"## Available Dates in CSV File\n\n"
        result += f"- **Total trading days:** {total_days}\n"
        result += f"- **Date range:** {min_date} to {max_date}\n\n"
        result += f"### First 10 dates:\n"
        for d in dates[:10]:
            result += f"- {d}\n"

        if len(dates) > 10:
            result += f"\n... and {len(dates) - 10} more dates\n"

        return result

    except Exception as e:
        return f"Error reading CSV file: {str(e)}"
