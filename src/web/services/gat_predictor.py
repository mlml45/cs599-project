"""GAT 预训练模型推理服务 — 加载模型 + 推理出初始权重

独立于方法一（分析师打分），纯量化模型推理，不需要 LLM。
数据来源：test_data/ 目录下的 A 股 CSV 文件。
"""

import base64
import io
import logging
import os
from typing import Any, Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from web.services.report_utils import prepend_model_header

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_PATH = os.path.join(_PROJECT_ROOT, "models", "gat_pretrained.pt")
TEST_DATA_DIR = os.path.join(_PROJECT_ROOT, "test_data")

FEATURE_DIM = 19
FEATURE_NAMES = [
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_60d",
    "vol_20d",
    "vol_60d",
    "rsi_14",
    "macd_signal",
    "drawdown_20d",
    "drawdown_60d",
    "downside_vol",
    "tail_risk_5pct",
    "trend_slope_20d",
    "amount_log_20d",
    "volume_change_20d",
    "price_vs_vwap",
    "range_20d",
    "price_volume_corr_20d",
    "cross_section_momentum_20d",
]

from web.services.simple_gat import PretrainedGAT


class GATPredictorService:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, model_path: str = MODEL_PATH, data_dir: str = TEST_DATA_DIR):
        if hasattr(self, "_loaded"):
            return
        self.model_path = model_path
        self.data_dir = data_dir
        self.model: Optional[PretrainedGAT] = None
        self.config: Optional[dict] = None
        self._loaded = False

    def load_model(self, force: bool = False) -> bool:
        if self._loaded and not force:
            return True
        if not os.path.exists(self.model_path):
            logger.warning(f"Model not found: {self.model_path}")
            return False
        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
            in_ch = ckpt.get("in_channels", FEATURE_DIM)
            self.model = PretrainedGAT(in_channels=in_ch)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()
            self.config = ckpt
            self._loaded = True
            logger.info(f"GAT model loaded from {self.model_path}")
            return True
        except Exception as exc:
            logger.error(f"Failed to load GAT model: {exc}")
            self._loaded = False
            return False

    def is_loaded(self) -> bool:
        return self._loaded

    def get_model_status(self) -> dict:
        if not os.path.exists(self.model_path):
            return {"loaded": False, "model_exists": False}
        if not self._loaded:
            return {"loaded": False, "model_exists": True}
        metrics = self.config.get("training_metrics", {}) if self.config else {}
        return {
            "loaded": True,
            "model_exists": True,
            "path": self.model_path,
            "trained_at": self.config.get("trained_at", "unknown") if self.config else "unknown",
            "metrics": metrics,
            "num_stocks": self.config.get("num_stocks", 0) if self.config else 0,
        }

    def predict_initial_weights(
        self,
        tickers: list[str],
        target_date: str,
        temperature: float = 2.0,
        min_weight: float = 0.01,
        max_weight: float = 0.55,
    ) -> dict:
        if not self._loaded and not self.load_model():
            raise RuntimeError("GAT model not loaded. Please train first.")

        raw_dfs = self._load_csv_data(tickers)
        dfs, missing_tickers = self._filter_data_by_target_date(raw_dfs, tickers, target_date)
        if len(dfs) < 2:
            raise ValueError("Need at least 2 stocks with data on or before target_date")

        stock_list = list(dfs.keys())
        feat_arr = self._compute_features_from_dfs(dfs, stock_list)
        edge_index, edge_attr = self._build_corr_graph_from_dfs(dfs, stock_list)

        x = torch.tensor(feat_arr, dtype=torch.float32)
        with torch.no_grad():
            explain = self.model.forward_with_explanations(x, edge_index, edge_attr)

        scores = explain["scores"].detach().numpy()
        graph_signal = explain["graph_signal"].detach().numpy()
        feature_signal = explain["feature_signal"].detach().numpy()
        feature_weight = explain["feature_weight"].detach().numpy()
        layer1_attention = explain["layer1_attention"].detach().numpy()
        layer2_attention = explain["layer2_attention"].detach().numpy()

        base_factor_scores = self._compute_base_factor_scores(feat_arr)
        blended_scores = self._blend_scores(scores, base_factor_scores)
        weights = self._scores_to_weights(blended_scores, temperature, min_weight, max_weight)
        confidence = self._compute_confidence(scores)
        risk_warnings = self._generate_risk_warnings(weights, stock_list)
        pie_chart = self._generate_pie_chart(dict(zip(stock_list, weights)))
        graph_edges = self._build_graph_edges_payload(stock_list, edge_index, edge_attr, layer2_attention)
        stock_explanations = self._build_stock_explanations(
            stock_list=stock_list,
            scores=scores,
            weights=weights,
            feat_arr=feat_arr,
            feature_weight=feature_weight,
            graph_signal=graph_signal,
            feature_signal=feature_signal,
            graph_edges=graph_edges,
        )
        summary_report = self._build_summary_report(
            stock_list=stock_list,
            weights=weights,
            confidence=confidence,
            rankings=[],
            stock_explanations=stock_explanations,
            graph_edges=graph_edges,
            missing_tickers=missing_tickers,
        )

        rankings = []
        order = np.argsort(-blended_scores)
        for rank, idx in enumerate(order):
            rankings.append({
                "ticker": stock_list[idx],
                "rank": rank + 1,
                "score": round(float(scores[idx]), 4),
                "blended_score": round(float(blended_scores[idx]), 4),
                "base_factor_score": round(float(base_factor_scores[idx]), 4),
                "weight": round(float(weights[idx]), 4),
            })
        summary_report = self._build_summary_report(
            stock_list=stock_list,
            weights=weights,
            confidence=confidence,
            rankings=rankings,
            stock_explanations=stock_explanations,
            graph_edges=graph_edges,
            missing_tickers=missing_tickers,
        )
        model_name = "GAT_pretrained"
        summary_report = prepend_model_header(summary_report, model_name)
        stock_explanations = {
            ticker: prepend_model_header(report, model_name)
            for ticker, report in stock_explanations.items()
        }

        return {
            "model_name": model_name,
            "weights": {stock_list[i]: round(float(weights[i]), 4) for i in range(len(stock_list))},
            "scores": {stock_list[i]: round(float(scores[i]), 4) for i in range(len(stock_list))},
            "blended_scores": {stock_list[i]: round(float(blended_scores[i]), 4) for i in range(len(stock_list))},
            "base_factor_scores": {stock_list[i]: round(float(base_factor_scores[i]), 4) for i in range(len(stock_list))},
            "graph_signals": {stock_list[i]: round(float(graph_signal[i]), 4) for i in range(len(stock_list))},
            "feature_signals": {stock_list[i]: round(float(feature_signal[i]), 4) for i in range(len(stock_list))},
            "rankings": rankings,
            "confidence": round(confidence, 4),
            "risk_warnings": risk_warnings,
            "pie_chart": pie_chart,
            "summary_report": summary_report,
            "stock_reports": stock_explanations,
            "graph_edges": graph_edges,
            "method": "GAT_pretrained",
            "target_date": target_date,
            "temperature": temperature,
            "missing_tickers": missing_tickers,
        }

    def _load_csv_data(self, tickers: list[str]) -> dict[str, pd.DataFrame]:
        file_map = self._scan_csv_files()
        result = {}
        for ticker in tickers:
            filepath = file_map.get(ticker)
            if filepath and os.path.isfile(filepath):
                df = pd.read_csv(filepath, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
                result[ticker] = df
        return result

    def _scan_csv_files(self) -> dict[str, str]:
        file_map = {}
        if not os.path.isdir(self.data_dir):
            return file_map
        for filename in os.listdir(self.data_dir):
            if not filename.endswith(".csv"):
                continue
            parts = filename.replace(".csv", "").split("_")
            if len(parts) >= 3:
                market = parts[-2].lower()
                code = parts[-1]
                ticker = f"{code}.{market}"
                file_map[ticker] = os.path.join(self.data_dir, filename)
        return file_map

    @staticmethod
    def _filter_data_by_target_date(
        dfs: dict[str, pd.DataFrame], tickers: list[str], target_date: str
    ) -> tuple[dict[str, pd.DataFrame], list[str]]:
        cutoff = pd.Timestamp(target_date)
        filtered = {}
        missing = []
        for ticker in tickers:
            df = dfs.get(ticker)
            if df is None or df.empty:
                missing.append(ticker)
                continue
            sliced = df[df["Date"] <= cutoff].copy()
            if len(sliced) < 61:
                missing.append(ticker)
                continue
            filtered[ticker] = sliced.reset_index(drop=True)
        return filtered, missing

    @staticmethod
    def _compute_features_from_dfs(dfs: dict[str, pd.DataFrame], stock_list: list[str]) -> np.ndarray:
        features = []
        trailing_ret_20d = []

        for stock_id in stock_list:
            df = dfs[stock_id]
            close = df["Close"].values.astype(np.float32)
            high = df["High"].values.astype(np.float32)
            low = df["Low"].values.astype(np.float32)
            volume = df["Volume"].values.astype(np.float32)
            amount = volume * close
            vwap = amount / np.where(volume == 0, 1, volume)
            t = len(close) - 1
            feat = _compute_single_feat(close, high, low, volume, amount, vwap, t)
            features.append(feat)
            if t >= 20 and close[t - 20] > 0 and not np.isnan(close[t]) and not np.isnan(close[t - 20]):
                trailing_ret_20d.append(close[t] / close[t - 20] - 1)
            else:
                trailing_ret_20d.append(np.nan)

        arr = np.array(features, dtype=np.float32)
        arr[:, 18] = _percentile_rank(np.array(trailing_ret_20d, dtype=np.float32))
        arr = _cross_sectional_rank(arr)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _build_corr_graph_from_dfs(dfs: dict[str, pd.DataFrame], stock_list: list[str]):
        n = len(stock_list)
        returns = []
        for stock_id in stock_list:
            close = dfs[stock_id]["Close"].values.astype(np.float32)
            ret = np.diff(close) / np.where(close[:-1] == 0, 1, close[:-1])
            returns.append(ret)

        min_len = min(len(r) for r in returns)
        ret_matrix = np.array([r[-min_len:] for r in returns], dtype=np.float32)
        std = np.std(ret_matrix, axis=1, keepdims=True)
        std[std < 1e-8] = 1e-8
        normed = (ret_matrix - ret_matrix.mean(axis=1, keepdims=True)) / std
        corr = np.abs(normed @ normed.T / min_len)
        np.fill_diagonal(corr, 0)

        top_k = min(8, n - 1)
        src, dst, weights = [], [], []
        for i in range(n):
            row = corr[i]
            if row.max() > 0:
                kth = min(top_k, n - 1)
                threshold = np.sort(row)[-kth]
                for j in np.where(row >= threshold)[0]:
                    if j != i and row[j] > 0:
                        src.append(i)
                        dst.append(j)
                        weights.append(float(row[j]))
            src.append(i)
            dst.append(i)
            weights.append(1.0)

        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(weights, dtype=torch.float32).view(-1, 1)
        return edge_index, edge_attr

    @staticmethod
    def _build_graph_edges_payload(
        stock_list: list[str],
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        layer2_attention: np.ndarray,
    ) -> list[dict[str, Any]]:
        src_idx = edge_index[0].tolist()
        dst_idx = edge_index[1].tolist()
        corr_weights = edge_attr.view(-1).tolist()
        attention_mean = layer2_attention.mean(axis=1).tolist()
        edges = []
        for idx, (src, dst) in enumerate(zip(src_idx, dst_idx)):
            edges.append({
                "source": stock_list[src],
                "target": stock_list[dst],
                "correlation": round(float(corr_weights[idx]), 4),
                "attention": round(float(attention_mean[idx]), 4),
                "is_self_loop": src == dst,
            })
        return edges

    @staticmethod
    def _build_stock_explanations(
        stock_list: list[str],
        scores: np.ndarray,
        weights: np.ndarray,
        feat_arr: np.ndarray,
        feature_weight: np.ndarray,
        graph_signal: np.ndarray,
        feature_signal: np.ndarray,
        graph_edges: list[dict[str, Any]],
    ) -> dict[str, str]:
        edges_by_target: dict[str, list[dict[str, Any]]] = {ticker: [] for ticker in stock_list}
        for edge in graph_edges:
            edges_by_target.setdefault(edge["target"], []).append(edge)

        reports: dict[str, str] = {}
        for idx, ticker in enumerate(stock_list):
            feature_pairs = []
            for feat_idx, feat_name in enumerate(FEATURE_NAMES):
                signed_strength = float(feat_arr[idx, feat_idx] * feature_weight[feat_idx])
                feature_pairs.append((feat_name, signed_strength, float(feat_arr[idx, feat_idx])))
            feature_pairs.sort(key=lambda item: abs(item[1]), reverse=True)
            top_features = feature_pairs[:5]

            neighbors = [
                edge for edge in edges_by_target.get(ticker, [])
                if not edge["is_self_loop"] and edge["attention"] > 0
            ]
            neighbors.sort(key=lambda item: (item["attention"], item["correlation"]), reverse=True)
            top_neighbors = neighbors[:3]

            feature_lines = "\n".join(
                f"- {name}: 排名值={raw_value:.3f}, 贡献={contrib:+.4f}"
                for name, contrib, raw_value in top_features
            ) or "- 没有明显占优的直接特征"
            neighbor_lines = "\n".join(
                f"- {edge['source']}: 注意力={edge['attention']:.4f}, 相关性={edge['correlation']:.4f}"
                for edge in top_neighbors
            ) or "- 图结构主要依赖个股自身信息"

            reports[ticker] = (
                f"## GAT 评分概览\n"
                f"- 分数: {scores[idx]:.4f}\n"
                f"- 初始权重: {weights[idx]:.2%}\n"
                f"- 图信号: {graph_signal[idx]:+.4f}\n"
                f"- 特征信号: {feature_signal[idx]:+.4f}\n\n"
                f"## 主要直接特征\n"
                f"{feature_lines}\n\n"
                f"## 主要图邻居\n"
                f"{neighbor_lines}\n"
            )
        return reports

    @staticmethod
    def _build_summary_report(
        stock_list: list[str],
        weights: np.ndarray,
        confidence: float,
        rankings: list[dict[str, Any]],
        stock_explanations: dict[str, str],
        graph_edges: list[dict[str, Any]],
        missing_tickers: list[str],
    ) -> str:
        ordered_weights = sorted(zip(stock_list, weights), key=lambda item: item[1], reverse=True)
        top_weights = "\n".join(
            f"- {ticker}: {weight:.2%}"
            for ticker, weight in ordered_weights[:5]
        )
        if rankings:
            ranking_lines = "\n".join(
                f"- 第 {item['rank']} 名 {item['ticker']}: 分数={item['score']:.4f}, 权重={item['weight']:.2%}"
                for item in rankings[:5]
            )
        else:
            ranking_lines = top_weights

        strongest_links = [
            edge for edge in graph_edges
            if not edge["is_self_loop"]
        ]
        strongest_links.sort(key=lambda item: (item["attention"], item["correlation"]), reverse=True)
        edge_lines = "\n".join(
            f"- {edge['source']} -> {edge['target']}: 注意力={edge['attention']:.4f}, 相关性={edge['correlation']:.4f}"
            for edge in strongest_links[:8]
        ) or "- 没有检测到明显的跨股票强连接"

        missing_text = ", ".join(missing_tickers) if missing_tickers else "无"
        return (
            f"## GAT 组合摘要\n"
            f"- 模型置信度: {confidence:.2%}\n"
            f"- 分析股票数: {len(stock_list)}\n"
            f"- 缺失股票: {missing_text}\n\n"
            f"## 排名靠前标的\n"
            f"{ranking_lines}\n\n"
            f"## 建议初始权重\n"
            f"{top_weights}\n\n"
            f"## 最强图连接\n"
            f"{edge_lines}\n"
        )

    @staticmethod
    def _compute_base_factor_scores(feat_arr: np.ndarray) -> np.ndarray:
        factor_combo = (
            0.45 * feat_arr[:, 2] +
            0.35 * feat_arr[:, 3] +
            0.10 * (1.0 - feat_arr[:, 4]) +
            0.10 * (1.0 - feat_arr[:, 8])
        )
        reversal_combo = (
            0.45 * (1.0 - feat_arr[:, 2]) +
            0.35 * (1.0 - feat_arr[:, 3]) +
            0.10 * (1.0 - feat_arr[:, 4]) +
            0.10 * (1.0 - feat_arr[:, 8])
        )
        return (0.65 * factor_combo + 0.35 * reversal_combo).astype(np.float32)

    @staticmethod
    def _blend_scores(gat_scores: np.ndarray, base_factor_scores: np.ndarray,
                      gat_weight: float = 0.55) -> np.ndarray:
        gat_rank = _percentile_rank(gat_scores.astype(np.float32))
        base_rank = _percentile_rank(base_factor_scores.astype(np.float32))
        return (gat_weight * gat_rank + (1.0 - gat_weight) * base_rank).astype(np.float32)

    @staticmethod
    def _scores_to_weights(scores: np.ndarray, temperature: float,
                           min_w: float, max_w: float) -> np.ndarray:
        del temperature
        rank_scores = _percentile_rank(scores.astype(np.float32))
        signal = np.clip(rank_scores - 0.35, 0.0, None)
        signal = np.power(signal, 1.5)
        if signal.sum() <= 1e-8:
            signal = np.ones_like(signal, dtype=np.float32)
        baseline = np.full_like(signal, 0.05, dtype=np.float32)
        blended = baseline + signal
        weights = blended / blended.sum()
        return _project_bounded_simplex(weights.astype(np.float32), min_w, max_w)

    @staticmethod
    def _compute_confidence(scores: np.ndarray) -> float:
        if len(scores) < 2:
            return 0.5
        scaled = torch.tensor(scores, dtype=torch.float32)
        probs = torch.softmax(scaled, dim=0)
        entropy = -(probs * torch.log(probs + 1e-8)).sum()
        max_entropy = np.log(len(scores))
        return float(1 - entropy / max_entropy) if max_entropy > 0 else 0.5

    @staticmethod
    def _generate_risk_warnings(weights: np.ndarray, tickers: list[str]) -> list[str]:
        warnings = []
        max_w = weights.max()
        if max_w > 0.30:
            idx = np.argmax(weights)
            warnings.append(f"{tickers[idx]} 权重 {max_w:.1%} 超过 30%，集中度偏高")
        top2 = np.sort(weights)[-2:].sum()
        if top2 > 0.60:
            warnings.append(f"前两大持仓合计 {top2:.1%}，分散度不足")
        if len(tickers) <= 3:
            warnings.append("持仓数量较少，建议至少 4-5 只以分散风险")
        return warnings

    @staticmethod
    def _generate_pie_chart(weights: dict[str, float]) -> str:
        tickers = list(weights.keys())
        values = [weights[ticker] for ticker in tickers]
        colors = plt.cm.Set3(np.linspace(0, 1, len(tickers)))

        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        wedges, _, _ = ax.pie(
            values, labels=None, autopct="%1.2f%%", startangle=90,
            colors=colors, wedgeprops=dict(width=0.7, edgecolor="white", linewidth=2),
        )
        legend_labels = [f"{ticker}: {value:.2%}" for ticker, value in zip(tickers, values)]
        ax.legend(wedges, legend_labels, title="Stock Weights",
                  loc="center left", bbox_to_anchor=(1, 0, 0.5, 1), fontsize=10)
        ax.set_title("GAT Model Predicted Weights", fontsize=14, fontweight="bold", pad=20)
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")


def _ema(data: np.ndarray, span: int) -> np.ndarray:
    alpha = 2 / (span + 1)
    ema = np.zeros_like(data)
    ema[0] = data[0]
    for i in range(1, len(data)):
        ema[i] = alpha * data[i] + (1 - alpha) * ema[i - 1]
    return ema


def _compute_single_feat(close, high, low, volume, amount, vwap, t) -> np.ndarray:
    """从 DataFrame 列计算 19 维特征（与训练脚本一致）"""
    lookback = 60
    s = max(0, t - lookback)
    c = close[s:t + 1]
    h = high[s:t + 1]
    lo = low[s:t + 1]
    v = volume[s:t + 1]
    a = amount[s:t + 1]
    vw = vwap[s:t + 1]

    if len(c) < 10:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    prev = np.concatenate([[c[0]], c[:-1]])
    ret = (c - prev) / np.where(prev == 0, 1, np.abs(prev))
    ret[0] = 0

    feat = []

    for w in [5, 10, 20, 60]:
        if len(c) > w and not np.isnan(c[-w - 1]):
            feat.append(c[-1] / c[-w - 1] - 1)
        else:
            feat.append(0)

    for w in [20, 60]:
        feat.append(np.nanstd(ret[-w:]) * np.sqrt(252) if len(ret) >= w else 0)

    if len(ret) >= 14:
        delta = np.diff(c[-15:])
        gain = np.where(delta > 0, delta, 0)
        loss_ = np.where(delta < 0, -delta, 0)
        avg_gain = np.mean(gain)
        avg_loss = np.mean(loss_)
        rs = avg_gain / avg_loss if avg_loss > 0 else 100
        feat.append(100 - 100 / (1 + rs))
    else:
        feat.append(50)

    if len(c) >= 26:
        macd_line = _ema(c, 12) - _ema(c, 26)
        feat.append(1 if macd_line[-1] > _ema(macd_line, 9)[-1] else -1)
    else:
        feat.append(0)

    if len(c) >= 20:
        peak = np.maximum.accumulate(c[-20:])
        feat.append(np.min((c[-20:] - peak) / np.where(peak == 0, 1, peak)))
    else:
        feat.append(0)

    if len(c) >= 60:
        peak60 = np.maximum.accumulate(c[-60:])
        feat.append(np.min((c[-60:] - peak60) / np.where(peak60 == 0, 1, peak60)))
    else:
        feat.append(0)

    neg_ret = ret[ret < 0]
    feat.append(np.nanstd(neg_ret) * np.sqrt(252) if len(neg_ret) > 2 else 0)

    if len(ret) >= 30:
        window = ret[-60:] if len(ret) >= 60 else ret
        feat.append(np.percentile(window, 5))
    else:
        feat.append(0)

    if len(c) >= 20:
        slope = np.polyfit(np.arange(20), c[-20:], 1)[0]
        feat.append(slope / c[-1] if c[-1] != 0 else 0)
    else:
        feat.append(0)

    feat.append(np.log1p(_nanmean_or_zero(a[-20:])) if len(a) >= 20 else 0)

    if len(v) >= 40:
        ma20 = _nanmean_or_zero(v[-20:])
        ma40 = _nanmean_or_zero(v[-40:-20])
        feat.append(ma20 / ma40 - 1 if ma40 > 0 else 0)
    else:
        feat.append(0)

    if len(vw) > 0 and not np.isnan(vw[-1]) and vw[-1] != 0:
        feat.append(c[-1] / vw[-1] - 1)
    else:
        feat.append(0)

    if len(lo) >= 20:
        range_ = (h[-20:] - lo[-20:]) / np.where(lo[-20:] == 0, 1, lo[-20:])
        feat.append(_nanmean_or_zero(range_))
    else:
        feat.append(0)

    if len(ret) >= 20 and len(v) >= 20:
        r_slice = ret[-20:]
        v_slice = v[-20:]
        valid = ~(np.isnan(r_slice) | np.isnan(v_slice))
        if valid.sum() >= 10:
            corr = np.corrcoef(r_slice[valid], v_slice[valid])[0, 1]
            feat.append(corr if not np.isnan(corr) else 0)
        else:
            feat.append(0)
    else:
        feat.append(0)

    feat.append(0.5)

    arr = np.array(feat, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _percentile_rank(values: np.ndarray) -> np.ndarray:
    valid = ~np.isnan(values)
    result = np.full(values.shape, 0.5, dtype=np.float32)
    if valid.sum() < 2:
        return result
    order = np.argsort(values[valid])
    ranks = np.zeros(int(valid.sum()), dtype=np.float32)
    ranks[order] = np.arange(len(order), dtype=np.float32)
    result[valid] = ranks / max(len(order) - 1, 1)
    return result


def _nanmean_or_zero(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    valid = values[~np.isnan(values)]
    if len(valid) == 0:
        return 0.0
    return float(np.mean(valid))


def _cross_sectional_rank(feat_arr: np.ndarray) -> np.ndarray:
    ranked = np.zeros_like(feat_arr, dtype=np.float32)
    for col in range(feat_arr.shape[1]):
        ranked[:, col] = _percentile_rank(feat_arr[:, col])
    return ranked


def _project_bounded_simplex(weights: np.ndarray, min_w: float, max_w: float) -> np.ndarray:
    n = len(weights)
    if n == 0:
        return weights

    min_w = max(0.0, min_w)
    max_w = min(1.0, max_w)
    if min_w * n > 1.0:
        min_w = 1.0 / n
    if max_w * n < 1.0:
        max_w = 1.0

    projected = np.clip(weights.astype(np.float64), min_w, max_w)
    active = np.ones(n, dtype=bool)

    for _ in range(10):
        residual = 1.0 - projected.sum()
        if abs(residual) < 1e-9 or not active.any():
            break
        projected[active] += residual / active.sum()
        projected = np.clip(projected, min_w, max_w)
        active = (projected > min_w + 1e-12) & (projected < max_w - 1e-12)

    projected = np.clip(projected, min_w, max_w)
    projected /= projected.sum()
    return projected.astype(np.float32)
