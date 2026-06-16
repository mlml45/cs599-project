import json
import os
from datetime import datetime


def get_data_in_range(ticker, start_date, end_date, data_type, data_dir, period=None):
    """
    Gets finnhub data: try local file first, fall back to Finnhub API.
    Args:
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        data_type (str): Type of data from finnhub to fetch. Can be insider_trans, SEC_filings, news_data, insider_senti, or fin_as_reported.
        data_dir (str): Directory where the data is saved.
        period (str): Default to none, if there is a period specified, should be annual or quarterly.
    """

    if period:
        data_path = os.path.join(
            data_dir,
            "finnhub_data",
            data_type,
            f"{ticker}_{period}_data_formatted.json",
        )
    else:
        data_path = os.path.join(
            data_dir, "finnhub_data", data_type, f"{ticker}_data_formatted.json"
        )

    # Try local file first
    if os.path.isfile(data_path):
        with open(data_path, "r") as f:
            data = json.load(f)
        filtered_data = {}
        for key, value in data.items():
            if start_date <= key <= end_date and len(value) > 0:
                filtered_data[key] = value
        return filtered_data

    # Fallback: real-time Finnhub API
    return _fetch_from_api(ticker, start_date, end_date, data_type)


def _get_finnhub_client():
    """Get Finnhub client with API key from config or env."""
    try:
        import finnhub
        api_key = os.getenv("FINNHUB_API_KEY", "")
        if not api_key:
            # Try loading from tradingagents config
            try:
                from tradingagents.dataflows.config import get_config
                cfg = get_config()
                api_key = cfg.get("finnhub_api_key", "")
            except Exception:
                pass
        if api_key:
            return finnhub.Client(api_key=api_key)
    except ImportError:
        pass
    return None


def _fetch_from_api(ticker, start_date, end_date, data_type):
    """Fetch data from Finnhub API in real-time."""
    client = _get_finnhub_client()
    if client is None:
        return {}

    try:
        if data_type == "news_data":
            return _fetch_news(client, ticker, start_date, end_date)
        elif data_type == "insider_senti":
            return _fetch_insider_sentiment(client, ticker, start_date, end_date)
        elif data_type == "insider_trans":
            return _fetch_insider_transactions(client, ticker, start_date, end_date)
    except Exception as e:
        print(f"Finnhub API error ({data_type}): {e}")

    return {}


def _fetch_news(client, ticker, start_date, end_date):
    """Fetch company news from Finnhub API."""
    news = client.company_news(ticker, _from=start_date, to=end_date)
    if not news:
        return {}

    result = {}
    for item in news:
        dt = datetime.utcfromtimestamp(item.get("datetime", 0)).strftime("%Y-%m-%d")
        if dt < start_date or dt > end_date:
            continue
        entry = {
            "headline": item.get("headline", ""),
            "summary": item.get("summary", ""),
            "source": item.get("source", ""),
            "url": item.get("url", ""),
        }
        if dt not in result:
            result[dt] = []
        result[dt].append(entry)

    return result


def _fetch_insider_sentiment(client, ticker, start_date, end_date):
    """Fetch insider sentiment from Finnhub API."""
    from datetime import datetime as dt_mod
    start = dt_mod.strptime(start_date, "%Y-%m-%d")
    data = client.insider_sentiment(ticker, start.strftime("%Y-%m"),
                                     end_date.replace("-", "")[:6])
    if not data.get("data"):
        return {}

    result = {}
    for item in data["data"]:
        month_str = f"{item['year']}-{item['month']:02d}"
        key = month_str + "-01"
        if key not in result:
            result[key] = []
        result[key].append({
            "mspr": item.get("mspr", 0),
            "change": item.get("change", 0),
            "month": month_str,
        })
    return result


def _fetch_insider_transactions(client, ticker, start_date, end_date):
    """Fetch insider transactions from Finnhub API."""
    data = client.stock_insider_transactions(ticker, _from=start_date, to=end_date)
    if not data.get("data"):
        return {}

    result = {}
    for item in data["data"]:
        dt = item.get("transactionDate", "")
        if not dt:
            continue
        if dt < start_date or dt > end_date:
            continue
        if dt not in result:
            result[dt] = []
        result[dt].append({
            "name": item.get("name", ""),
            "share": item.get("share", 0),
            "change": item.get("change", 0),
            "transactionPrice": item.get("transactionPrice", 0),
            "transactionCode": item.get("transactionCode", ""),
            "filingDate": item.get("filingDate", ""),
            "transactionDate": item.get("transactionDate", ""),
            "symbol": item.get("symbol", ""),
            "isDerivative": item.get("isDerivative", False),
            "currency": item.get("currency", ""),
            "source": item.get("source", ""),
            "id": item.get("id", ""),
        })
    return result
