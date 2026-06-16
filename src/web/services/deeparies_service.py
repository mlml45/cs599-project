"""Independent DeepAries integration service.

This wraps the upstream DeepAries code as a standalone portfolio method
without coupling it to the TradingAgents analyst workflow.
"""

from __future__ import annotations

import contextlib
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np
import pandas as pd

from web.services.gat_portfolio import load_stock_data

logger = logging.getLogger(__name__)


@dataclass
class DeepAriesPaths:
    project_root: Path
    vendor_root: Path
    data_root: Path
    checkpoint_root: Path
    result_root: Path


class DeepAriesService:
    """Standalone service for preparing, training and inferring DeepAries."""

    def __init__(self) -> None:
        project_root = Path(__file__).resolve().parents[2]
        self.paths = DeepAriesPaths(
            project_root=project_root,
            vendor_root=project_root / "third_party" / "deeparies",
            data_root=project_root / "data",
            checkpoint_root=project_root / "models" / "deeparies_checkpoints",
            result_root=project_root / "results" / "deeparies",
        )
        self.paths.checkpoint_root.mkdir(parents=True, exist_ok=True)
        self.paths.result_root.mkdir(parents=True, exist_ok=True)
        self._ensure_vendor_import_path()

    def _ensure_vendor_import_path(self) -> None:
        vendor_path = str(self.paths.vendor_root)
        if vendor_path not in sys.path:
            sys.path.insert(0, vendor_path)

    def _import_data_prep(self):
        from data_provider import data_prep

        return data_prep

    def _import_experiment(self):
        from exp.exp_DeepAries import Exp_DeepAries
        from utils.tools import fix_seed, initialize_logger

        return Exp_DeepAries, fix_seed, initialize_logger

    def dataset_dir(self, market: str) -> Path:
        return self.paths.data_root / market

    def ticker_file_path(self, market: str) -> Path:
        return self.dataset_dir(market) / f"complete_{market}_tickers.csv"

    def raw_csv_path(self, market: str) -> Path:
        return self.dataset_dir(market) / f"{market}_data.csv"

    def processed_csv_path(self, market: str, data_type: str = "general") -> Path:
        return self.dataset_dir(market) / f"{market}_{data_type}_data.csv"

    def list_checkpoints(self, market: str | None = None) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        if not self.paths.checkpoint_root.exists():
            return entries

        for path in sorted(self.paths.checkpoint_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            checkpoint = path / "checkpoint.pth"
            if not path.is_dir() or not checkpoint.exists():
                continue
            if market and f"_{market}_" not in path.name:
                continue
            entries.append(
                {
                    "name": path.name,
                    "path": str(path),
                    "updated_at": path.stat().st_mtime,
                }
            )
        return entries

    def prepare_market_data(
        self,
        market: str,
        tickers: Iterable[str],
        start_date: str,
        end_date: str,
        threshold: float = 0.1,
        force_download: bool = False,
        local_data_dir: str | None = None,
    ) -> dict[str, Any]:
        data_prep = self._import_data_prep()
        tickers = [str(ticker).strip() for ticker in tickers if str(ticker).strip()]
        if not tickers:
            raise ValueError("tickers must not be empty")

        dataset_dir = self.dataset_dir(market)
        dataset_dir.mkdir(parents=True, exist_ok=True)

        ticker_file = self.ticker_file_path(market)
        pd.DataFrame({"ticker": tickers}).to_csv(ticker_file, index=False, encoding="utf-8")

        raw_path = self.raw_csv_path(market)
        processed_path = self.processed_csv_path(market)

        raw_built = False
        if not force_download:
            raw_built = self._build_raw_data_from_local(
                tickers=tickers,
                start_date=start_date,
                end_date=end_date,
                output_csv=raw_path,
                local_data_dir=local_data_dir,
            )

        if force_download or (not raw_built and not raw_path.exists()):
            data_prep.fetch_and_save_ticker_data(
                ticker_list=tickers,
                output_csv=str(raw_path),
                start_date=start_date,
                end_date=end_date,
                threshold=threshold,
            )

        if force_download or not processed_path.exists():
            preprocessor = data_prep.YfinancePreprocessor(
                input_path=str(raw_path),
                output_path=str(processed_path),
            )
            preprocessor.make_feature()

        if not processed_path.exists():
            raise FileNotFoundError(f"Processed DeepAries dataset not found: {processed_path}")

        df = pd.read_csv(processed_path)
        return {
            "market": market,
            "dataset_dir": str(dataset_dir),
            "raw_csv": str(raw_path),
            "processed_csv": str(processed_path),
            "num_rows": int(len(df)),
            "num_tickers": int(df["tic"].nunique()) if "tic" in df.columns else 0,
            "tickers": sorted(df["tic"].dropna().astype(str).unique().tolist()) if "tic" in df.columns else tickers,
        }

    def _build_raw_data_from_local(
        self,
        *,
        tickers: list[str],
        start_date: str,
        end_date: str,
        output_csv: Path,
        local_data_dir: str | None = None,
    ) -> bool:
        data_dir = local_data_dir or str(self.paths.project_root / "test_data")
        try:
            dfs = load_stock_data(tickers, data_dir, start_date=start_date, end_date=end_date)
        except Exception as exc:
            logger.info("DeepAries local data preparation skipped: %s", exc)
            return False

        frames: list[pd.DataFrame] = []
        for ticker in tickers:
            df = dfs.get(ticker)
            if df is None or df.empty:
                logger.warning("DeepAries local data missing for %s", ticker)
                return False

            date_col = "Date" if "Date" in df.columns else "date"
            required_cols = {"Open", "Close", "High", "Low", "Volume"}
            if date_col not in df.columns or not required_cols.issubset(df.columns):
                logger.warning("DeepAries local data columns missing for %s", ticker)
                return False

            local_df = df.copy()
            local_df[date_col] = pd.to_datetime(local_df[date_col], utc=True).dt.tz_localize(None).dt.normalize()
            local_df = local_df[[date_col, "Open", "Close", "High", "Low", "Volume"]].copy()
            local_df["Adj Close"] = local_df["Close"]
            local_df["tic"] = ticker
            local_df.columns = ["date", "open", "close", "high", "low", "volume", "adjclose", "tic"]
            local_df = local_df[["date", "tic", "open", "close", "high", "low", "adjclose", "volume"]]
            frames.append(local_df)

        if not frames:
            return False

        final_df = pd.concat(frames, ignore_index=True)
        final_df["date"] = pd.to_datetime(final_df["date"]).dt.normalize()
        ticker_counts = final_df.groupby("date")["tic"].nunique()
        expected_count = len(tickers)
        complete_dates = ticker_counts[ticker_counts == expected_count].index
        final_df = final_df[final_df["date"].isin(complete_dates)].copy()
        if final_df.empty:
            raise ValueError("No overlapping local dates found for selected DeepAries tickers")

        final_df.sort_values(by=["date", "tic"], inplace=True)
        final_df.to_csv(output_csv, index=False)
        return True

    def _load_processed_dataframe(self, market: str, data_type: str = "general") -> pd.DataFrame:
        processed_path = self.processed_csv_path(market, data_type=data_type)
        if not processed_path.exists():
            raise FileNotFoundError(
                f"DeepAries processed data not found: {processed_path}. "
                f"Run data preparation first."
            )
        return pd.read_csv(processed_path)

    def _build_args(
        self,
        market: str,
        data_type: str = "general",
        *,
        model: str = "iTransformer",
        use_gpu: bool = True,
        horizons: Iterable[int] = (1, 5, 20),
        seq_len: int = 20,
        label_len: int = 5,
        train_epochs: int = 1,
        valid_year: str = "2023-10-01",
        test_year: str = "2024-01-01",
        learning_rate: float = 1e-5,
        num_stocks: int | None = None,
        fee_rate: float = 0.0001,
        complex_fee: bool = False,
        temperature: float = 1.0,
        checkpoint_dir: str | None = None,
        is_training: int = 0,
    ) -> tuple[SimpleNamespace, str]:
        import torch

        df = self._load_processed_dataframe(market, data_type=data_type)
        num_features = int(df.shape[1] - 2)
        total_stocks = int(df["tic"].nunique())
        selected_num_stocks = min(num_stocks or total_stocks, total_stocks)
        horizons = tuple(int(value) for value in horizons)
        pred_len = horizons[-1]
        effective_use_gpu = bool(use_gpu and torch.cuda.is_available())

        args = SimpleNamespace(
            seed=42,
            model=model,
            is_training=is_training,
            temperature=temperature,
            market=market,
            data=data_type,
            root_path=f"./data/{market}/",
            data_path=f"{market}_data.csv",
            checkpoints=str(self.paths.checkpoint_root),
            checkpoint_dir=checkpoint_dir,
            valid_year=valid_year,
            test_year=test_year,
            seq_len=seq_len,
            label_len=label_len,
            pred_len=pred_len,
            freq="d",
            horizons=list(horizons),
            enc_in=num_features,
            dec_in=num_features,
            c_out=1,
            d_model=512,
            n_heads=8,
            e_layers=2,
            d_layers=1,
            d_ff=2048,
            dropout=0.05,
            output_attention=False,
            factor=1,
            embed="timeF",
            activation="gelu",
            use_adappo=True,
            num_workers=1,
            itr=1,
            train_epochs=train_epochs,
            patience=3,
            learning_rate=learning_rate,
            use_amp=False,
            lradj="type1",
            use_gpu=effective_use_gpu,
            gpu=0,
            use_multi_gpu=False,
            devices="0",
            fee_rate=fee_rate,
            complex_fee=complex_fee,
            num_stocks=selected_num_stocks,
            total_stocks=total_stocks,
            batch_size=1,
        )

        setting = "_".join(
            [
                model,
                "DeepAries",
                market,
                data_type,
                f"num_stocks({selected_num_stocks})",
                f"sl({seq_len})",
                f"pl({pred_len})",
            ]
        )
        return args, setting

    def _create_result_logger(self, setting: str):
        _, _, initialize_logger = self._import_experiment()
        result_dir = self.paths.result_root / setting
        result_dir.mkdir(parents=True, exist_ok=True)
        return initialize_logger(str(result_dir))

    def train_model(
        self,
        market: str,
        *,
        data_type: str = "general",
        model: str = "iTransformer",
        horizons: Iterable[int] = (1, 5, 20),
        seq_len: int = 20,
        label_len: int = 5,
        train_epochs: int = 3,
        valid_year: str = "2023-10-01",
        test_year: str = "2024-01-01",
        learning_rate: float = 1e-5,
        num_stocks: int | None = None,
        use_gpu: bool = True,
    ) -> dict[str, Any]:
        Exp_DeepAries, fix_seed, _ = self._import_experiment()
        args, setting = self._build_args(
            market,
            data_type=data_type,
            model=model,
            use_gpu=use_gpu,
            horizons=horizons,
            seq_len=seq_len,
            label_len=label_len,
            train_epochs=train_epochs,
            valid_year=valid_year,
            test_year=test_year,
            learning_rate=learning_rate,
            num_stocks=num_stocks,
            is_training=1,
        )
        self._create_result_logger(setting)
        fix_seed(args.seed)
        exp = Exp_DeepAries(args, setting)
        exp.train(setting)
        final_pf = exp.backtest(setting, load=False)
        return {
            "market": market,
            "setting": setting,
            "checkpoint_dir": str(self.paths.checkpoint_root / setting),
            "final_portfolio_value": float(final_pf),
        }

    def _resolve_checkpoint_name(self, setting: str, checkpoint_dir: str | None) -> str:
        if checkpoint_dir:
            return checkpoint_dir

        preferred = f"{setting}_pretrained"
        preferred_path = self.paths.checkpoint_root / preferred / "checkpoint.pth"
        if preferred_path.exists():
            return preferred

        for entry in self.list_checkpoints():
            if entry["name"].startswith(f"{setting}_"):
                return entry["name"]

        raise FileNotFoundError(
            f"No DeepAries checkpoint found for setting '{setting}'. "
            f"Expected one under {self.paths.checkpoint_root}."
        )

    def _find_market_checkpoint(self, model: str, market: str, data_type: str) -> str | None:
        prefix = f"{model}_DeepAries_{market}_{data_type}_"
        for entry in self.list_checkpoints(market=market):
            if entry["name"].startswith(prefix):
                return entry["name"]
        return None

    @staticmethod
    def _parse_num_stocks_from_checkpoint(checkpoint_name: str) -> int | None:
        match = re.search(r"num_stocks\((\d+)\)", checkpoint_name)
        return int(match.group(1)) if match else None

    def _load_exp_with_checkpoint(
        self,
        market: str,
        *,
        data_type: str = "general",
        model: str = "iTransformer",
        horizons: Iterable[int] = (1, 5, 20),
        seq_len: int = 20,
        label_len: int = 5,
        valid_year: str = "2023-10-01",
        test_year: str = "2024-01-01",
        num_stocks: int | None = None,
        checkpoint_dir: str | None = None,
        use_gpu: bool = True,
    ):
        Exp_DeepAries, fix_seed, _ = self._import_experiment()
        inferred_checkpoint = checkpoint_dir or self._find_market_checkpoint(model, market, data_type)
        inferred_num_stocks = num_stocks
        if inferred_num_stocks is None and inferred_checkpoint:
            inferred_num_stocks = self._parse_num_stocks_from_checkpoint(inferred_checkpoint)
        args, setting = self._build_args(
            market,
            data_type=data_type,
            model=model,
            use_gpu=use_gpu,
            horizons=horizons,
            seq_len=seq_len,
            label_len=label_len,
            valid_year=valid_year,
            test_year=test_year,
            num_stocks=inferred_num_stocks,
            checkpoint_dir=inferred_checkpoint,
            is_training=0,
        )
        self._create_result_logger(setting)
        fix_seed(args.seed)
        exp = Exp_DeepAries(args, setting)

        import torch

        resolved_checkpoint = self._resolve_checkpoint_name(setting, inferred_checkpoint)
        checkpoint_path = self.paths.checkpoint_root / resolved_checkpoint / "checkpoint.pth"
        checkpoint = torch.load(checkpoint_path, map_location=exp.device)
        exp.model.load_state_dict(checkpoint)
        exp.model.eval()
        return exp, args, setting, resolved_checkpoint

    @staticmethod
    def _zero_decoder_input(batch_y, pred_len: int):
        import torch

        dec_zeros = torch.zeros_like(batch_y[:, -pred_len:, :])
        label_len = batch_y.shape[1] - pred_len
        return torch.cat([batch_y[:, :label_len, :], dec_zeros], dim=1)

    def _extract_latest_inference(
        self,
        exp,
        args: SimpleNamespace,
    ) -> dict[str, Any]:
        dataset, _ = exp._get_data("backtest")
        if len(dataset) <= 0:
            raise ValueError("DeepAries backtest dataset is empty")

        idx = len(dataset) - 1
        batch_x, batch_y, batch_x_mark, batch_y_mark, ground_true = exp.env.get_sample(
            dataset, idx, exp.device
        )
        dec_zeros = self._zero_decoder_input(batch_y, args.pred_len)

        with contextlib.suppress(Exception):
            ground_true = ground_true.detach().cpu().numpy()

        with self._torch_no_grad():
            scores, _, _, selected_period_indices = exp.model.pi(
                batch_x, batch_x_mark, dec_zeros, batch_y_mark
            )

        top_indices = self._torch_topk(scores, args.num_stocks)
        selected_scores = scores[top_indices]
        topk_weights = self._torch_softmax(selected_scores / args.temperature)
        final_weights = self._torch_zeros_like(scores)
        final_weights[top_indices] = topk_weights

        current_date = pd.to_datetime(dataset.unique_dates[idx + args.seq_len]).strftime("%Y-%m-%d")
        tickers_on_date = self._tickers_for_date(dataset, current_date)

        weights_np = self._to_numpy(final_weights)
        scores_np = self._to_numpy(scores)
        top_indices_np = self._to_numpy(top_indices).astype(int).tolist()
        selected_horizon_idx = int(self._to_numpy(selected_period_indices).item())
        selected_horizon = int(args.horizons[selected_horizon_idx])

        allocations = []
        for asset_idx in top_indices_np:
            if asset_idx >= len(tickers_on_date):
                continue
            allocations.append(
                {
                    "ticker": tickers_on_date[asset_idx],
                    "weight": float(weights_np[asset_idx]),
                    "score": float(scores_np[asset_idx]),
                }
            )

        allocations.sort(key=lambda item: item["weight"], reverse=True)

        return {
            "trade_date": current_date,
            "selected_horizon_days": selected_horizon,
            "selected_horizon_index": selected_horizon_idx,
            "weights": {item["ticker"]: item["weight"] for item in allocations},
            "ranking": allocations,
            "universe_tickers": tickers_on_date,
        }

    def _compute_backtest_metrics(self, exp, args: SimpleNamespace) -> dict[str, Any]:
        dataset, _ = exp._get_data("backtest")
        n_data = len(dataset)
        env = exp.env.__class__(args)
        env.reset()
        portfolio_values = [1.0]
        portfolio_dates = [dataset.unique_dates[0]]
        i = 0

        while i < n_data:
            batch_x, batch_y, batch_x_mark, batch_y_mark, ground_true = exp.env.get_sample(
                dataset, i, exp.device
            )
            dec_zeros = self._zero_decoder_input(batch_y, args.pred_len)
            with self._torch_no_grad():
                scores, _, _, selected_period_indices = exp.model.pi(
                    batch_x, batch_x_mark, dec_zeros, batch_y_mark
                )

            current_date = dataset.unique_dates[i + args.seq_len]
            top_indices = self._torch_topk(scores, args.num_stocks)
            selected_scores = scores[top_indices]
            topk_weights = self._torch_softmax(selected_scores / args.temperature)
            final_weights = self._torch_zeros_like(scores)
            final_weights[top_indices] = topk_weights
            returns = ground_true[:, selected_period_indices]
            chosen_horizon = int(args.horizons[int(self._to_numpy(selected_period_indices).item())])
            env.step(final_weights, returns)
            portfolio_values.append(float(env.portfolio_value))
            portfolio_dates.append(current_date)
            i += chosen_horizon

        dates = pd.to_datetime(portfolio_dates)
        final_pf = float(env.portfolio_value)
        total_return = float((final_pf - portfolio_values[0]) / portfolio_values[0])
        days = max(int((dates[-1] - dates[0]).days), 1)
        annualized_return = float(final_pf ** (365 / days) - 1)
        cummax = np.maximum.accumulate(portfolio_values)
        drawdowns = (np.array(portfolio_values) - cummax) / cummax
        max_drawdown = float(drawdowns.min())
        return {
            "final_portfolio_value": final_pf,
            "total_return": total_return,
            "annualized_return": annualized_return,
            "max_drawdown": max_drawdown,
            "equity_curve": [
                {
                    "date": pd.to_datetime(date_value).strftime("%Y-%m-%d"),
                    "value": float(value),
                }
                for date_value, value in zip(portfolio_dates, portfolio_values)
            ],
        }

    def predict_portfolio(
        self,
        market: str,
        *,
        data_type: str = "general",
        model: str = "iTransformer",
        horizons: Iterable[int] = (1, 5, 20),
        seq_len: int = 20,
        label_len: int = 5,
        valid_year: str = "2023-10-01",
        test_year: str = "2024-01-01",
        num_stocks: int | None = None,
        checkpoint_dir: str | None = None,
        use_gpu: bool = True,
    ) -> dict[str, Any]:
        exp, args, setting, resolved_checkpoint = self._load_exp_with_checkpoint(
            market,
            data_type=data_type,
            model=model,
            horizons=horizons,
            seq_len=seq_len,
            label_len=label_len,
            valid_year=valid_year,
            test_year=test_year,
            num_stocks=num_stocks,
            checkpoint_dir=checkpoint_dir,
            use_gpu=use_gpu,
        )
        latest = self._extract_latest_inference(exp, args)
        metrics = self._compute_backtest_metrics(exp, args)
        return {
            "market": market,
            "setting": setting,
            "checkpoint_dir": resolved_checkpoint,
            **latest,
            "backtest_metrics": metrics,
        }

    @staticmethod
    def _tickers_for_date(dataset, date_str: str) -> list[str]:
        date_value = pd.to_datetime(date_str)
        date_index = dataset.df.index.get_level_values("date")
        mask = date_index == date_value
        tickers = dataset.df[mask].index.get_level_values("tic").astype(str).tolist()
        return tickers

    @staticmethod
    def _torch_no_grad():
        import torch

        return torch.no_grad()

    @staticmethod
    def _torch_topk(scores, k: int):
        import torch

        return torch.topk(scores, k, dim=0).indices

    @staticmethod
    def _torch_softmax(values):
        import torch

        return torch.softmax(values, dim=0)

    @staticmethod
    def _torch_zeros_like(values):
        import torch

        return torch.zeros_like(values)

    @staticmethod
    def _to_numpy(value):
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            return value.numpy()
        return np.asarray(value)
