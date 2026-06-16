import requests
import time
import json
from datetime import datetime, timedelta
from contextlib import contextmanager
from typing import Annotated
import os
import re

ticker_to_company = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "GOOGL": "Google",
    "AMZN": "Amazon",
    "TSLA": "Tesla",
    "NVDA": "Nvidia",
    "TSM": "Taiwan Semiconductor Manufacturing Company OR TSMC",
    "JPM": "JPMorgan Chase OR JP Morgan",
    "JNJ": "Johnson & Johnson OR JNJ",
    "V": "Visa",
    "WMT": "Walmart",
    "META": "Meta OR Facebook",
    "AMD": "AMD",
    "INTC": "Intel",
    "QCOM": "Qualcomm",
    "BABA": "Alibaba",
    "ADBE": "Adobe",
    "NFLX": "Netflix",
    "CRM": "Salesforce",
    "PYPL": "PayPal",
    "PLTR": "Palantir",
    "MU": "Micron",
    "SQ": "Block OR Square",
    "ZM": "Zoom",
    "CSCO": "Cisco",
    "SHOP": "Shopify",
    "ORCL": "Oracle",
    "X": "Twitter OR X",
    "SPOT": "Spotify",
    "AVGO": "Broadcom",
    "ASML": "ASML ",
    "TWLO": "Twilio",
    "SNAP": "Snap Inc.",
    "TEAM": "Atlassian",
    "SQSP": "Squarespace",
    "UBER": "Uber",
    "ROKU": "Roku",
    "PINS": "Pinterest",
}


def fetch_top_from_category(
    category: Annotated[
        str, "Category to fetch top post from. Collection of subreddits."
    ],
    date: Annotated[str, "Date to fetch top posts from."],
    max_limit: Annotated[int, "Maximum number of posts to fetch."],
    query: Annotated[str, "Optional query to search for in the subreddit."] = None,
    data_path: Annotated[
        str,
        "Path to the data folder. Default is 'reddit_data'.",
    ] = "reddit_data",
):
    base_path = data_path

    all_content = []

    category_path = os.path.join(base_path, category)
    has_local_data = os.path.isdir(category_path) and any(
        f.endswith(".jsonl") for f in os.listdir(category_path)
    ) if os.path.isdir(category_path) else False

    if has_local_data:
        return _fetch_from_local(base_path, category, date, max_limit, query)
    else:
        return _fetch_from_reddit_api(category, date, max_limit, query)


def _fetch_from_local(base_path, category, date, max_limit, query):
    """Original local .jsonl file reading logic."""
    all_content = []
    category_path = os.path.join(base_path, category)
    category_files = [f for f in os.listdir(category_path) if f.endswith(".jsonl")]

    if max_limit < len(category_files):
        raise ValueError(
            "REDDIT FETCHING ERROR: max limit is less than the number of files in the category."
        )

    limit_per_subreddit = max_limit // len(category_files)

    for data_file in os.listdir(category_path):
        if not data_file.endswith(".jsonl"):
            continue

        all_content_curr_subreddit = []

        with open(os.path.join(category_path, data_file), "rb") as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue

                parsed_line = json.loads(line)

                post_date = datetime.utcfromtimestamp(
                    parsed_line["created_utc"]
                ).strftime("%Y-%m-%d")
                if post_date != date:
                    continue

                if "company" in category and query:
                    search_terms = []
                    if "OR" in ticker_to_company[query]:
                        search_terms = ticker_to_company[query].split(" OR ")
                    else:
                        search_terms = [ticker_to_company[query]]
                    search_terms.append(query)

                    found = False
                    for term in search_terms:
                        if re.search(
                            term, parsed_line["title"], re.IGNORECASE
                        ) or re.search(term, parsed_line["selftext"], re.IGNORECASE):
                            found = True
                            break
                    if not found:
                        continue

                post = {
                    "title": parsed_line["title"],
                    "content": parsed_line["selftext"],
                    "url": parsed_line["url"],
                    "upvotes": parsed_line["ups"],
                    "posted_date": post_date,
                }
                all_content_curr_subreddit.append(post)

        all_content_curr_subreddit.sort(key=lambda x: x["upvotes"], reverse=True)
        all_content.extend(all_content_curr_subreddit[:limit_per_subreddit])

    return all_content


def _fetch_from_reddit_api(category, date, max_limit, query):
    """Fetch posts from Reddit via public JSON API (no auth needed)."""
    all_content = []

    # Map categories to subreddits
    subreddit_map = {
        "global_news": ["worldnews", "news"],
        "company_news": ["stocks", "investing", "SecurityAnalysis"],
    }
    subreddits = subreddit_map.get(category, ["stocks"])

    search_query = None
    if "company" in category and query:
        company_name = ticker_to_company.get(query, query)
        search_query = f"{query} {company_name}"

    target_date = datetime.strptime(date, "%Y-%m-%d")
    target_ts_start = int(target_date.timestamp())
    target_ts_end = int((target_date + timedelta(days=1)).timestamp())

    headers = {
        "User-Agent": "TradingAgents/1.0 (research bot)",
    }

    for sub in subreddits:
        try:
            if search_query:
                url = f"https://www.reddit.com/r/{sub}/search.json?q={search_query}&sort=top&restrict_sr=on&limit={max_limit}"
            else:
                url = f"https://www.reddit.com/r/{sub}/top.json?t=day&limit={max_limit}"

            resp = requests.get(url, headers=headers, timeout=10)
            if resp.status_code != 200:
                continue

            data = resp.json()
            for child in data.get("data", {}).get("children", []):
                post_data = child.get("data", {})
                created = post_data.get("created_utc", 0)

                # Filter by target date
                if created < target_ts_start or created >= target_ts_end:
                    # Also accept posts from the last 7 days if no exact match
                    days_diff = (target_date - datetime.utcfromtimestamp(created)).days
                    if abs(days_diff) > 7:
                        continue

                title = post_data.get("title", "")
                selftext = post_data.get("selftext", "")

                # For company news, filter by company mention
                if "company" in category and query:
                    search_terms = [query]
                    company = ticker_to_company.get(query, "")
                    if "OR" in company:
                        search_terms.extend(company.split(" OR "))
                    else:
                        search_terms.append(company)

                    found = any(
                        re.search(term, title + " " + selftext, re.IGNORECASE)
                        for term in search_terms
                    )
                    if not found:
                        continue

                all_content.append({
                    "title": title,
                    "content": selftext[:500],
                    "url": f"https://reddit.com{post_data.get('permalink', '')}",
                    "upvotes": post_data.get("ups", 0),
                    "posted_date": datetime.utcfromtimestamp(created).strftime("%Y-%m-%d"),
                })

            time.sleep(1)  # Rate limit

        except Exception as e:
            print(f"Reddit API error (r/{sub}): {e}")
            continue

    all_content.sort(key=lambda x: x["upvotes"], reverse=True)
    return all_content[:max_limit]

    limit_per_subreddit = max_limit // len(category_files)

    for data_file in os.listdir(os.path.join(base_path, category)):
        # check if data_file is a .jsonl file
        if not data_file.endswith(".jsonl"):
            continue

        all_content_curr_subreddit = []

        with open(os.path.join(base_path, category, data_file), "rb") as f:
            for i, line in enumerate(f):
                # skip empty lines
                if not line.strip():
                    continue

                parsed_line = json.loads(line)

                # select only lines that are from the date
                post_date = datetime.utcfromtimestamp(
                    parsed_line["created_utc"]
                ).strftime("%Y-%m-%d")
                if post_date != date:
                    continue

                # if is company_news, check that the title or the content has the company's name (query) mentioned
                if "company" in category and query:
                    search_terms = []
                    if "OR" in ticker_to_company[query]:
                        search_terms = ticker_to_company[query].split(" OR ")
                    else:
                        search_terms = [ticker_to_company[query]]

                    search_terms.append(query)

                    found = False
                    for term in search_terms:
                        if re.search(
                            term, parsed_line["title"], re.IGNORECASE
                        ) or re.search(term, parsed_line["selftext"], re.IGNORECASE):
                            found = True
                            break

                    if not found:
                        continue

                post = {
                    "title": parsed_line["title"],
                    "content": parsed_line["selftext"],
                    "url": parsed_line["url"],
                    "upvotes": parsed_line["ups"],
                    "posted_date": post_date,
                }

                all_content_curr_subreddit.append(post)

        # sort all_content_curr_subreddit by upvote_ratio in descending order
        all_content_curr_subreddit.sort(key=lambda x: x["upvotes"], reverse=True)

        all_content.extend(all_content_curr_subreddit[:limit_per_subreddit])

    return all_content
