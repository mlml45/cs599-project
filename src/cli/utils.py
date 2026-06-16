import questionary
from typing import List, Optional, Tuple, Dict
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich import box
from rich.align import Align
from rich.rule import Rule
from rich.text import Text
from rich.table import Table
from cli.models import AnalystType
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph
import questionary
from questionary import Choice

console = Console()

# LLM Provider options
LLM_PROVIDERS = [
    ("OpenAI", "openai"),
    ("Anthropic", "anthropic"),
    ("Google", "google"),
    ("Openrouter", "openrouter"),
    ("Ollama", "ollama"),
    ("Zhipu AI (GLM)", "zhipu"),
]

# Base URL options for each provider
BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/",
    "google": "https://generativelanguage.googleapis.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
    "zhipu": "https://open.bigmodel.cn/api/paas/v4/",
}

# Shallow thinking agent options for each provider
SHALLOW_AGENT_OPTIONS = {
    "openai": [
        ("GPT-4o-mini - Fast and efficient for quick tasks", "gpt-4o-mini"),
        ("GPT-4.1-nano - Ultra-lightweight model for basic operations", "gpt-4.1-nano"),
        ("GPT-4.1-mini - Compact model with good performance", "gpt-4.1-mini"),
        ("GPT-4o - Standard model with solid capabilities", "gpt-4o"),
    ],
    "anthropic": [
        ("Claude Haiku 3.5 - Fast inference and standard capabilities", "claude-3-5-haiku-latest"),
        ("Claude Sonnet 3.5 - Highly capable standard model", "claude-3-5-sonnet-latest"),
        ("Claude Sonnet 3.7 - Exceptional hybrid reasoning and agentic capabilities", "claude-3-7-sonnet-latest"),
        ("Claude Sonnet 4 - High performance and excellent reasoning", "claude-sonnet-4-0"),
    ],
    "google": [
        ("Gemini 2.0 Flash-Lite - Cost efficiency and low latency", "gemini-2.0-flash-lite"),
        ("Gemini 2.0 Flash - Next generation features, speed, and thinking", "gemini-2.0-flash"),
        ("Gemini 2.5 Flash - Adaptive thinking, cost efficiency", "gemini-2.5-flash-preview-05-20"),
    ],
    "openrouter": [
        ("Meta: Llama 4 Scout", "meta-llama/llama-4-scout:free"),
        ("Meta: Llama 3.3 8B Instruct - A lightweight and ultra-fast variant of Llama 3.3 70B", "meta-llama/llama-3.3-8b-instruct:free"),
        ("google/gemini-2.0-flash-exp:free - Gemini Flash 2.0 offers a significantly faster time to first token", "google/gemini-2.0-flash-exp:free"),
    ],
    "ollama": [
        ("llama3.1 local", "llama3.1"),
        ("llama3.2 local", "llama3.2"),
    ],
    "zhipu": [
        ("GLM-4-Flash - Fast and cost-effective", "glm-4-flash"),
        ("GLM-4-Air - Ultra-fast response", "glm-4-air"),
        ("GLM-4-Airx - Fast with enhanced capabilities", "glm-4-airx"),
        ("GLM-4-Plus - Advanced reasoning and analysis", "glm-4-plus"),
    ],
}

# Deep thinking agent options for each provider
DEEP_AGENT_OPTIONS = {
    "openai": [
        ("GPT-4.1-nano - Ultra-lightweight model for basic operations", "gpt-4.1-nano"),
        ("GPT-4.1-mini - Compact model with good performance", "gpt-4.1-mini"),
        ("GPT-4o - Standard model with solid capabilities", "gpt-4o"),
        ("o4-mini - Specialized reasoning model (compact)", "o4-mini"),
        ("o3-mini - Advanced reasoning model (lightweight)", "o3-mini"),
        ("o3 - Full advanced reasoning model", "o3"),
        ("o1 - Premier reasoning and problem-solving model", "o1"),
    ],
    "anthropic": [
        ("Claude Haiku 3.5 - Fast inference and standard capabilities", "claude-3-5-haiku-latest"),
        ("Claude Sonnet 3.5 - Highly capable standard model", "claude-3-5-sonnet-latest"),
        ("Claude Sonnet 3.7 - Exceptional hybrid reasoning and agentic capabilities", "claude-3-7-sonnet-latest"),
        ("Claude Sonnet 4 - High performance and excellent reasoning", "claude-sonnet-4-0"),
        ("Claude Opus 4 - Most powerful Anthropic model", "claude-opus-4-0"),
    ],
    "google": [
        ("Gemini 2.0 Flash-Lite - Cost efficiency and low latency", "gemini-2.0-flash-lite"),
        ("Gemini 2.0 Flash - Next generation features, speed, and thinking", "gemini-2.0-flash"),
        ("Gemini 2.5 Flash - Adaptive thinking, cost efficiency", "gemini-2.5-flash-preview-05-20"),
        ("Gemini 2.5 Pro", "gemini-2.5-pro-preview-06-05"),
    ],
    "openrouter": [
        ("DeepSeek V3 - a 685B-parameter, mixture-of-experts model", "deepseek/deepseek-chat-v3-0324:free"),
        ("Deepseek - latest iteration of the flagship chat model family from the DeepSeek team.", "deepseek/deepseek-chat-v3-0324:free"),
    ],
    "ollama": [
        ("llama3.1 local", "llama3.1"),
        ("qwen3", "qwen3"),
    ],
    "zhipu": [
        ("GLM-4-Flash - Fast and cost-effective", "glm-4-flash"),
        ("GLM-4-Air - Ultra-fast response", "glm-4-air"),
        ("GLM-4-Airx - Fast with enhanced capabilities", "glm-4-airx"),
        ("GLM-4-Plus - Advanced reasoning and analysis", "glm-4-plus"),
    ],
}

# Analyst order for interactive selection
ANALYST_ORDER = [
    ("Market Analyst", AnalystType.MARKET),
    ("Social Media Analyst", AnalystType.SOCIAL),
    ("News Analyst", AnalystType.NEWS),
    ("Fundamentals Analyst", AnalystType.FUNDAMENTALS),
]

# Analyst type mapping for name mapping
ANALYST_TYPE_MAP = {
    "market": AnalystType.MARKET,
    "social": AnalystType.SOCIAL,
    "news": AnalystType.NEWS,
    "fundamentals": AnalystType.FUNDAMENTALS,
}


def select_analysts() -> List[AnalystType]:
    """Select analysts using an interactive checkbox."""
    choices = questionary.checkbox(
        "Select Your [Analysts Team]:",
        choices=[
            questionary.Choice(display, value=value) for display, value in ANALYST_ORDER
        ],
        instruction="\n- Press Space to select/unselect analysts\n- Press 'a' to select/unselect all analysts\n- Press Enter when done",
        validate=lambda x: len(x) > 0 or "You must select at least one analyst.",
        style=questionary.Style(
            [
                ("checkbox-selected", "fg:green"),
                ("selected", "fg:green noinherit"),
                ("highlighted", "noinherit"),
                ("pointer", "noinherit"),
            ]
        ),
    ).ask()
    if not choices:
        console.print("\n[red]No analysts selected. Exiting...[/red]")
        exit(1)
    return choices


def select_research_depth() -> int:
    """Select research depth using an interactive selection."""
    DEPTH_OPTIONS = [
        ("Shallow - Quick research, few debate and strategy discussion rounds", 1),
        ("Medium - Middle ground, moderate debate rounds and strategy discussion", 3),
        ("Deep - Comprehensive research, in depth debate and strategy discussion", 5),
    ]
    choice = questionary.select(
        "Select Your [Research Depth]:",
        choices=[
            questionary.Choice(display, value=value) for display, value in DEPTH_OPTIONS
        ],
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style(
            [
                ("selected", "fg:yellow noinherit"),
                ("highlighted", "fg:yellow noinherit"),
                ("pointer", "fg:yellow noinherit"),
            ]
        ),
    ).ask()
    if choice is None:
        console.print("\n[red]No research depth selected. Exiting...[/red]")
        exit(1)
    return choice


def select_shallow_thinking_agent(provider) -> str:
    """Select shallow thinking llm engine using an interactive selection."""
    choice = questionary.select(
        "Select Your [Quick-Thinking LLM Engine]:",
        choices=[
            questionary.Choice(display, value=value)
            for display, value in SHALLOW_AGENT_OPTIONS[provider.lower()]
        ],
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style(
            [
                ("selected", "fg:magenta noinherit"),
                ("highlighted", "fg:magenta noinherit"),
                ("pointer", "fg:magenta noinherit"),
            ]
        ),
    ).ask()
    if choice is None:
        console.print("\n[red]No shallow thinking llm engine selected. Exiting...[/red]")
        exit(1)
    return choice


def select_deep_thinking_agent(provider) -> str:
    """Select deep thinking llm engine using an interactive selection."""
    choice = questionary.select(
        "Select Your [Deep-Thinking LLM Engine]:",
        choices=[
            questionary.Choice(display, value=value)
            for display, value in DEEP_AGENT_OPTIONS[provider.lower()]
        ],
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style(
            [
                ("selected", "fg:magenta noinherit"),
                ("highlighted", "fg:magenta noinherit"),
                ("pointer", "fg:magenta noinherit"),
            ]
        ),
    ).ask()
    if choice is None:
        console.print("\n[red]No deep thinking llm engine selected. Exiting...[/red]")
        exit(1)
    return choice


def select_llm_provider() -> Tuple[str, str]:
    """Select the LLM provider using interactive selection."""
    choice = questionary.select(
        "Select your LLM Provider:",
        choices=[
            questionary.Choice(display, value=(display, value))
            for display, value in LLM_PROVIDERS
        ],
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style(
            [
                ("selected", "fg:magenta noinherit"),
                ("highlighted", "fg:magenta noinherit"),
                ("pointer", "fg:magenta noinherit"),
            ]
        ),
    ).ask()
    if choice is None:
        console.print("\n[red]No LLM provider selected. Exiting...[/red]")
        exit(1)
    display_name, provider_key = choice
    url = BASE_URLS.get(provider_key, "")
    print(f"You selected: {display_name}\tURL: {url}")
    return provider_key, url


def select_data_source() -> Tuple[bool, str]:
    """Select data source: online API or local CSV file.

    Returns:
        Tuple[bool, str]: (use_local_data, csv_path)
            - use_local_data: True if using local CSV, False if using online API
            - csv_path: Path to CSV file (empty string if using online)
    """
    import os
    import pandas as pd
    from pathlib import Path

    DATA_SOURCES = [
        ("Online API - Fetch real-time data from Yahoo Finance", "online"),
        ("Local CSV - Use your own CSV file from test_data folder", "local"),
    ]

    choice = questionary.select(
        "Select Your [Data Source]:",
        choices=[
            questionary.Choice(display, value=value) for display, value in DATA_SOURCES
        ],
        instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        style=questionary.Style(
            [
                ("selected", "fg:cyan noinherit"),
                ("highlighted", "fg:cyan noinherit"),
                ("pointer", "fg:cyan noinherit"),
            ]
        ),
    ).ask()

    if choice is None:
        console.print("\n[red]No data source selected. Exiting...[/red]")
        exit(1)

    if choice == "online":
        return False, ""

    # Local CSV mode - let user select or input file path
    local_data_dir = Path(__file__).parent.parent / "test_data"
    local_data_dir.mkdir(exist_ok=True)

    # List available CSV files in test_data
    csv_files = list(local_data_dir.glob("*.csv")) if local_data_dir.exists() else []

    if csv_files:
        console.print(f"\n[cyan]Found {len(csv_files)} CSV files in test_data folder:[/cyan]")
        for f in csv_files:
            console.print(f"  - {f.name}")

        # Ask user to select from existing files or input custom path
        file_choice = questionary.select(
            "Select a CSV file or input custom path:",
            choices=[
                questionary.Choice(f"📁 {f.name}", value=str(f)) for f in csv_files
            ] + [
                questionary.Choice("✏️  Enter custom file path", value="custom")
            ],
            instruction="\n- Use arrow keys to navigate\n- Press Enter to select",
        ).ask()

        if file_choice == "custom":
            csv_path = questionary.path(
                "Enter the path to your CSV file:",
                validate=lambda x: Path(x).exists() or "File does not exist"
            ).ask()
            if not csv_path:
                console.print("\n[red]No file path provided. Exiting...[/red]")
                exit(1)
        else:
            csv_path = file_choice
    else:
        console.print("\n[yellow]No CSV files found in test_data folder.[/yellow]")
        csv_path = questionary.path(
            "Enter the path to your CSV file:",
            validate=lambda x: Path(x).exists() or "File does not exist"
        ).ask()
        if not csv_path:
            console.print("\n[red]No file path provided. Exiting...[/red]")
            exit(1)

    # Validate CSV file and show available dates
    try:
        df = pd.read_csv(csv_path)
        console.print(f"\n[green]CSV file loaded successfully![/green]")
        console.print(f"[dim]Columns: {list(df.columns)}[/dim]")
        console.print(f"[dim]Rows: {len(df)}[/dim]")

        # Try to find date column
        date_col = None
        for col in ['Date', 'date', 'DATE', 'datetime', 'Datetime']:
            if col in df.columns:
                date_col = col
                break

        if date_col:
            # Show available date range
            df[date_col] = pd.to_datetime(df[date_col])
            min_date = df[date_col].min().strftime("%Y-%m-%d")
            max_date = df[date_col].max().strftime("%Y-%m-%d")
            console.print(f"[cyan]Available date range: {min_date} to {max_date}[/cyan]")

    except Exception as e:
        console.print(f"\n[red]Error reading CSV file: {e}[/red]")
        exit(1)

    return True, csv_path


def get_available_dates_from_csv(csv_path: str) -> list:
    """Get list of available dates from a CSV file."""
    import pandas as pd

    try:
        df = pd.read_csv(csv_path)
        date_col = None
        for col in ['Date', 'date', 'DATE', 'datetime', 'Datetime']:
            if col in df.columns:
                date_col = col
                break

        if date_col:
            df[date_col] = pd.to_datetime(df[date_col])
            return sorted(df[date_col].dt.strftime("%Y-%m-%d").unique().tolist())
        return []
    except:
        return []


def validate_date_in_csv(csv_path: str, date_str: str) -> bool:
    """Check if a date exists in the CSV file."""
    import pandas as pd

    try:
        df = pd.read_csv(csv_path)
        date_col = None
        for col in ['Date', 'date', 'DATE', 'datetime', 'Datetime']:
            if col in df.columns:
                date_col = col
                break

        if date_col:
            df['date_only'] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")
            return date_str in df['date_only'].values
        return False
    except:
        return False


