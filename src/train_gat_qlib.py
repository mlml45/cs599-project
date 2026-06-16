"""
GAT 预训练模型 — 基于 qlib 全量 A 股日线数据训练
训练目标：预测股票未来 20 日相对收益排名
输出：models/gat_pretrained.pt + models/gat_training_config.json

用法：
  python train_gat_qlib.py                  # 默认 80 epochs
  python train_gat_qlib.py --epochs 5       # 快速测试
  python train_gat_qlib.py --epochs 100     # 完整训练
"""

import argparse
import json
import os
import sys
import time
import logging
from datetime import datetime

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

from web.services.simple_gat import PretrainedGAT

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

QLIB_DIR = r"C:\Users\QWB\.qlib\qlib_data\cn_data"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
PROGRESS_FILE = os.path.join(OUTPUT_DIR, "gat_training_progress.json")
HISTORY_FILE = os.path.join(OUTPUT_DIR, "gat_training_history.json")
CURVE_FILE = os.path.join(OUTPUT_DIR, "gat_training_curves.png")
BENCHMARK_FILE = os.path.join(OUTPUT_DIR, "gat_benchmark.json")
BENCHMARK_PNG = os.path.join(OUTPUT_DIR, "gat_benchmark.png")

# ─────────────────── 1. 数据读取 ───────────────────


def load_calendar(qlib_dir: str) -> list[str]:
    path = os.path.join(qlib_dir, "calendars", "day.txt")
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def parse_instruments(qlib_dir: str, filename: str = "all.txt") -> dict[str, list[tuple[int, int]]]:
    """解析 instruments 文件，返回 {stock_id: [(start_idx, end_idx), ...]}"""
    cal = load_calendar(qlib_dir)
    date_to_idx = {d: i for i, d in enumerate(cal)}
    path = os.path.join(qlib_dir, "instruments", filename)
    instruments: dict[str, list[tuple[int, int]]] = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            stock_id = parts[0].lower()
            start_idx = date_to_idx.get(parts[1])
            end_idx = date_to_idx.get(parts[2])
            if start_idx is not None and end_idx is not None:
                instruments.setdefault(stock_id, []).append((start_idx, end_idx))
    return instruments


def load_stock_bin(qlib_dir: str, stock_id: str, calendar_len: int) -> dict[str, np.ndarray]:
    """读取单只股票的全部特征 .bin 文件，对齐到 calendar 长度"""
    feat_dir = os.path.join(qlib_dir, "features", stock_id)
    if not os.path.isdir(feat_dir):
        return {}
    result = {}
    for feat_name in ["open", "high", "low", "close", "adjclose",
                      "volume", "amount", "change", "factor", "vwap"]:
        bin_path = os.path.join(feat_dir, f"{feat_name}.day.bin")
        if not os.path.exists(bin_path):
            continue
        raw = np.fromfile(bin_path, dtype=np.float32)
        if len(raw) >= calendar_len:
            data = raw[-calendar_len:].copy()
        else:
            data = np.full(calendar_len, np.nan, dtype=np.float32)
            data[calendar_len - len(raw):] = raw
        result[feat_name] = data
    return result


def build_active_index(instruments: dict, start_idx: int, end_idx: int) -> dict[int, list[str]]:
    """预建 calendar_idx → active_stocks 映射，避免每次遍历全部 instruments"""
    index: dict[int, list[str]] = {}
    for stock_id, ranges in instruments.items():
        for s, e in ranges:
            for idx in range(max(s, start_idx), min(e, end_idx) + 1):
                index.setdefault(idx, []).append(stock_id)
    return index


def get_active_stocks_fast(active_index: dict, calendar_idx: int) -> list[str]:
    return active_index.get(calendar_idx, [])


def load_all_stocks(qlib_dir: str, instruments: dict, calendar: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """加载全部活跃股票的 qlib 数据"""
    cal_len = len(calendar)
    all_data = {}
    feat_dir = os.path.join(qlib_dir, "features")
    for stock_id in os.listdir(feat_dir):
        if not (stock_id.startswith("sh") or stock_id.startswith("sz")):
            continue
        if stock_id not in instruments:
            continue
        data = load_stock_bin(qlib_dir, stock_id, cal_len)
        if "close" in data:
            all_data[stock_id] = data
    return all_data


def filter_stocks_with_data(
    stock_data: dict, instruments: dict, start_idx: int, end_idx: int
) -> list[str]:
    """筛选在训练期间有足够数据的股票"""
    valid = []
    for stock_id, ranges in instruments.items():
        if stock_id not in stock_data:
            continue
        close = stock_data[stock_id].get("close")
        if close is None:
            continue
        has_range = False
        for s, e in ranges:
            if s <= end_idx and e >= start_idx:
                has_range = True
                break
        if not has_range:
            continue
        non_nan = ~np.isnan(close[start_idx:end_idx + 1])
        if non_nan.sum() > 120:
            valid.append(stock_id)
    return valid


# ─────────────────── 2. 特征工程（19 维）───────────────────


def compute_single_features(close: np.ndarray, high: np.ndarray, low: np.ndarray,
                            volume: np.ndarray, amount: np.ndarray, vwap: np.ndarray,
                            t: int, lookback: int = 60) -> np.ndarray:
    """计算单只股票在时间 t 的 19 维特征向量"""
    feat = []
    s = max(0, t - lookback)
    c = close[s:t + 1]
    h = high[s:t + 1]
    lo = low[s:t + 1]
    v = volume[s:t + 1]
    a = amount[s:t + 1]
    vw = vwap[s:t + 1]

    if len(c) < 10 or np.any(np.isnan(c[-10:])):
        return np.zeros(19, dtype=np.float32)

    prev = np.concatenate([[c[0]], c[:-1]])
    ret = (c - prev) / np.where(prev == 0, 1, np.abs(prev))
    ret[0] = 0

    # 收益率 (4): 5d/10d/20d/60d
    for w in [5, 10, 20, 60]:
        if len(c) > w:
            r = c[-1] / c[-w - 1] - 1 if not np.isnan(c[-w - 1]) else 0
            feat.append(r)
        else:
            feat.append(0)

    # 波动率 (2): 20d/60d 年化
    for w in [20, 60]:
        if len(ret) >= w:
            feat.append(np.nanstd(ret[-w:]) * np.sqrt(252))
        else:
            feat.append(0)

    # RSI-14 (1)
    if len(ret) >= 14:
        delta = np.diff(c[-15:])
        gain = np.where(delta > 0, delta, 0)
        loss_ = np.where(delta < 0, -delta, 0)
        ag = np.mean(gain)
        al = np.mean(loss_)
        rs = ag / al if al > 0 else 100
        feat.append(100 - 100 / (1 + rs))
    else:
        feat.append(50)

    # MACD 信号 (1)
    if len(c) >= 26:
        ema12 = _ema(c, 12)
        ema26 = _ema(c, 26)
        macd_line = ema12 - ema26
        signal_line = _ema(macd_line, 9)
        feat.append(1 if macd_line[-1] > signal_line[-1] else -1)
    else:
        feat.append(0)

    # 最大回撤 20d (1)
    if len(c) >= 20:
        peak = np.maximum.accumulate(c[-20:])
        dd = (c[-20:] - peak) / np.where(peak == 0, 1, peak)
        feat.append(np.min(dd))
    else:
        feat.append(0)

    # 最大回撤 60d (1)
    if len(c) >= 60:
        peak60 = np.maximum.accumulate(c[-60:])
        dd60 = (c[-60:] - peak60) / np.where(peak60 == 0, 1, peak60)
        feat.append(np.min(dd60))
    else:
        feat.append(0)

    # 下行风险 (1)
    neg_ret = ret[ret < 0]
    feat.append(np.nanstd(neg_ret) * np.sqrt(252) if len(neg_ret) > 2 else 0)

    # 尾部风险 5%分位 (1)
    if len(ret) >= 30:
        feat.append(np.percentile(ret[-60:], 5) if len(ret) >= 60 else np.percentile(ret, 5))
    else:
        feat.append(0)

    # 趋势斜率 (1)
    if len(c) >= 20:
        x = np.arange(20)
        y = c[-20:]
        slope = np.polyfit(x, y, 1)[0]
        feat.append(slope / c[-1] if c[-1] != 0 else 0)
    else:
        feat.append(0)

    # 成交额对数 (1)
    feat.append(np.log1p(_nanmean_or_zero(a[-20:])) if len(a) >= 20 else 0)

    # 成交量变化率 (1)
    if len(v) >= 40:
        ma20 = _nanmean_or_zero(v[-20:])
        ma40 = _nanmean_or_zero(v[-40:-20])
        feat.append(ma20 / ma40 - 1 if ma40 > 0 else 0)
    else:
        feat.append(0)

    # 价格 vs VWAP (1)
    if len(vw) > 0 and not np.isnan(vw[-1]) and vw[-1] != 0:
        feat.append(c[-1] / vw[-1] - 1)
    else:
        feat.append(0)

    # 振幅 (1)
    if len(lo) >= 20:
        range_ = (h[-20:] - lo[-20:]) / np.where(lo[-20:] == 0, 1, lo[-20:])
        feat.append(_nanmean_or_zero(range_))
    else:
        feat.append(0)

    # 量价相关系数 (1)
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

    # 截面排名占位 (1)，后面统一计算
    feat.append(0)

    arr = np.array(feat, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def _ema(data: np.ndarray, span: int) -> np.ndarray:
    alpha = 2 / (span + 1)
    ema = np.zeros_like(data)
    ema[0] = data[0]
    for i in range(1, len(data)):
        ema[i] = alpha * data[i] + (1 - alpha) * ema[i - 1]
    return ema


def _nanmean_or_zero(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    valid = values[~np.isnan(values)]
    if len(valid) == 0:
        return 0.0
    return float(np.mean(valid))


def compute_features_for_stocks(
    stock_data: dict, stock_list: list[str], t: int, lookback: int = 60
) -> tuple[np.ndarray, np.ndarray]:
    """计算多只股票在时间 t 的特征矩阵 + 未来 20 日收益率"""
    features = []
    future_returns = []
    for stock_id in stock_list:
        d = stock_data[stock_id]
        close = d["close"]
        feat = compute_single_features(
            close, d.get("high", close), d.get("low", close),
            d.get("volume", np.ones_like(close)),
            d.get("amount", np.ones_like(close)),
            d.get("vwap", close),
            t, lookback,
        )
        features.append(feat)
        # 未来 20 日收益率
        if t + 20 < len(close) and not np.isnan(close[t]) and close[t] > 0:
            if not np.isnan(close[t + 20]):
                future_returns.append(close[t + 20] / close[t] - 1)
            else:
                future_returns.append(np.nan)
        else:
            future_returns.append(np.nan)

    feat_arr = np.array(features, dtype=np.float32)
    ret_arr = np.array(future_returns, dtype=np.float32)

    # 截面排名（第 19 维特征）
    ret_20d = np.array([
        stock_data[s]["close"][t] / stock_data[s]["close"][t - 20] - 1
        if t >= 20 and stock_data[s]["close"][t - 20] > 0
        and not np.isnan(stock_data[s]["close"][t])
        and not np.isnan(stock_data[s]["close"][t - 20])
        else np.nan
        for s in stock_list
    ])
    valid_mask = ~np.isnan(ret_20d)
    if valid_mask.sum() > 1:
        order = np.argsort(np.nan_to_num(ret_20d, nan=0))
        rank = np.zeros(len(ret_20d))
        rank[order] = np.arange(len(ret_20d))
        rank_norm = rank / max(len(ret_20d) - 1, 1)
        feat_arr[:, 18] = np.where(valid_mask, rank_norm, 0.5)

    return feat_arr, ret_arr


# ─────────────────── 3. 图构建 ───────────────────


def build_corr_graph(
    stock_data: dict, stock_list: list[str], t: int,
    lookback: int = 60, top_k: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """构建相关性稀疏图，返回 edge_index (2, E) + edge_attr (E,)"""
    n = len(stock_list)
    s = max(0, t - lookback)
    returns_matrix = np.zeros((n, lookback), dtype=np.float32)

    for i, stock_id in enumerate(stock_list):
        close = stock_data[stock_id]["close"]
        window = close[s:t + 1]
        if len(window) < 2:
            continue
        ret = np.diff(window) / np.where(window[:-1] == 0, 1, np.abs(window[:-1]))
        ret = np.nan_to_num(ret, nan=0.0)
        if len(ret) >= lookback:
            returns_matrix[i] = ret[-lookback:]
        else:
            returns_matrix[i, -len(ret):] = ret

    # 向量化相关系数矩阵：一次算完
    std = np.std(returns_matrix, axis=1, keepdims=True)
    std[std < 1e-8] = 1e-8
    normed = (returns_matrix - returns_matrix.mean(axis=1, keepdims=True)) / std
    corr = np.abs(normed @ normed.T / lookback)
    np.fill_diagonal(corr, 0)

    # Top-K 稀疏化（向量化）
    src, dst, weights = [], [], []
    for i in range(n):
        row = corr[i]
        if row.max() > 0:
            kth = min(top_k, n - 1)
            threshold = np.sort(row)[-kth]
            mask = row >= threshold
            cols = np.where(mask)[0]
            for j in cols:
                if j != i:
                    src.append(i)
                    dst.append(j)
                    weights.append(float(row[j]))
        src.append(i)
        dst.append(i)
        weights.append(1.0)

    if len(src) == 0:
        # fallback: 只有自环
        for i in range(n):
            src.append(i)
            dst.append(i)
            weights.append(1.0)

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.tensor(weights, dtype=torch.float32).view(-1, 1)
    return edge_index, edge_attr


# ─────────────────── 4. 训练 ───────────────────


def percentile_rank(values: np.ndarray) -> np.ndarray:
    valid = ~np.isnan(values)
    result = np.full(values.shape, 0.5, dtype=np.float32)
    if valid.sum() < 2:
        return result
    order = np.argsort(values[valid])
    ranks = np.zeros(int(valid.sum()), dtype=np.float32)
    ranks[order] = np.arange(len(order), dtype=np.float32)
    result[valid] = ranks / max(len(order) - 1, 1)
    return result


def percentile_rank_tensor(values: torch.Tensor) -> torch.Tensor:
    if values.numel() < 2:
        return torch.full_like(values, 0.5, dtype=torch.float32)
    order = torch.argsort(values)
    ranks = torch.zeros(values.shape[0], device=values.device, dtype=torch.float32)
    ranks[order] = torch.arange(values.shape[0], device=values.device, dtype=torch.float32)
    return ranks / max(values.shape[0] - 1, 1)


def ranking_loss(scores: torch.Tensor, future_returns: np.ndarray) -> torch.Tensor:
    """组合损失：排序 + 极值回归 + 可微多空收益 + 集中度约束."""
    ret_t = torch.as_tensor(future_returns, dtype=torch.float32, device=scores.device)
    valid = ~torch.isnan(ret_t)
    if valid.sum() < 2:
        return scores.sum() * 0.0

    s = scores[valid]
    r = ret_t[valid]

    diff_score = s.unsqueeze(1) - s.unsqueeze(0)
    diff_return = r.unsqueeze(1) - r.unsqueeze(0)
    pair_mask = diff_return != 0
    if pair_mask.any():
        pair_target = (diff_return[pair_mask] > 0).float()
        rank_term = F.binary_cross_entropy_with_logits(diff_score[pair_mask], pair_target)
    else:
        rank_term = s.sum() * 0.0

    rank_target = percentile_rank_tensor(r)
    tail_weight = 1.0 + 2.0 * torch.abs(rank_target - 0.5)
    regression_term = torch.mean(tail_weight * (torch.sigmoid(s) - rank_target) ** 2)

    centered_r = r - torch.mean(r)
    scale = torch.std(centered_r).clamp_min(1e-6)
    normalized_r = centered_r / scale

    long_w = torch.softmax(s / 0.7, dim=0)
    short_w = torch.softmax(-s / 0.7, dim=0)
    long_term = -torch.sum(long_w * normalized_r)
    spread_term = -torch.sum((long_w - short_w) * normalized_r)

    weights = torch.softmax(s, dim=0)
    concentration_penalty = torch.sum(weights * weights)

    return (
        0.55 * rank_term
        + 0.20 * regression_term
        + 0.15 * long_term
        + 0.10 * spread_term
        + 0.03 * concentration_penalty
    )


def cross_sectional_rank(feat_arr: np.ndarray) -> np.ndarray:
    """将每个特征列转为截面 percentile rank (0~1)，保留相对排序"""
    result = np.zeros_like(feat_arr)
    for col in range(feat_arr.shape[1]):
        col_data = feat_arr[:, col]
        valid = ~np.isnan(col_data)
        if valid.sum() < 2:
            result[:, col] = 0.5
            continue
        order = np.argsort(col_data[valid])
        ranks = np.zeros(int(valid.sum()))
        ranks[order] = np.arange(len(order))
        ranks = ranks / max(len(order) - 1, 1)
        result[valid, col] = ranks
        result[~valid, col] = 0.5
    return result.astype(np.float32)


def compute_ic(scores: np.ndarray, returns: np.ndarray) -> float:
    valid = ~(np.isnan(returns) | np.isnan(scores))
    if valid.sum() < 5:
        return 0.0
    corr, _ = spearmanr(scores[valid], returns[valid])
    return float(corr) if not np.isnan(corr) else 0.0


def compute_ranking_accuracy(scores: np.ndarray, returns: np.ndarray) -> float:
    valid = ~(np.isnan(returns) | np.isnan(scores))
    if valid.sum() < 2:
        return 0.0
    s = scores[valid]
    r = returns[valid]
    pred_order = np.argsort(-s)
    actual_order = np.argsort(-r)
    correct = sum(1 for i in range(len(pred_order)) for j in range(i + 1, len(pred_order))
                  if (s[pred_order[i]] - s[pred_order[j]]) * (r[pred_order[i]] - r[pred_order[j]]) > 0)
    total = len(pred_order) * (len(pred_order) - 1) // 2
    return correct / total if total > 0 else 0.0


def compute_topk_precision(scores: np.ndarray, returns: np.ndarray, top_frac: float = 0.1) -> float:
    valid = ~(np.isnan(returns) | np.isnan(scores))
    if valid.sum() < 10:
        return 0.0
    s = scores[valid]
    r = returns[valid]
    top_k = max(1, int(len(s) * top_frac))
    pred_top = set(np.argsort(-s)[:top_k].tolist())
    actual_top = set(np.argsort(-r)[:top_k].tolist())
    return len(pred_top & actual_top) / top_k


def compute_topk_return(scores: np.ndarray, returns: np.ndarray, top_frac: float = 0.1) -> float:
    valid = ~(np.isnan(returns) | np.isnan(scores))
    if valid.sum() < 10:
        return 0.0
    s = scores[valid]
    r = returns[valid]
    top_k = max(1, int(len(s) * top_frac))
    pred_top = np.argsort(-s)[:top_k]
    return float(np.mean(r[pred_top]))


def compute_long_short_spread(scores: np.ndarray, returns: np.ndarray, top_frac: float = 0.1) -> float:
    valid = ~(np.isnan(returns) | np.isnan(scores))
    if valid.sum() < 10:
        return 0.0
    s = scores[valid]
    r = returns[valid]
    top_k = max(1, int(len(s) * top_frac))
    order = np.argsort(-s)
    top_ret = np.mean(r[order[:top_k]])
    bottom_ret = np.mean(r[order[-top_k:]])
    return float(top_ret - bottom_ret)


def compute_mean_return(returns: np.ndarray) -> float:
    valid = returns[~np.isnan(returns)]
    if len(valid) == 0:
        return 0.0
    return float(np.mean(valid))


def compute_selection_score(summary: dict) -> float:
    """Composite model-selection score aligned with deploy-time portfolio quality."""
    return float(
        summary.get("ic", 0.0)
        + 4.0 * summary.get("top10_excess", 0.0)
        + 3.0 * summary.get("long_short_spread", 0.0)
        + 0.2 * max(summary.get("rank_acc", 0.0) - 0.5, 0.0)
    )


def update_progress(epoch: int, total: int, loss: float, val_ic: float,
                    val_acc: float, status: str = "training", **extra):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    payload = {
        "status": status,
        "current_epoch": epoch,
        "total_epochs": total,
        "loss": round(loss, 6),
        "val_ic": round(val_ic, 6),
        "val_acc": round(val_acc, 6),
        "updated_at": datetime.now().isoformat(),
    }
    payload.update(extra)
    with open(PROGRESS_FILE, "w") as f:
        json.dump(payload, f)


def load_model_checkpoint(model_path: str) -> tuple[PretrainedGAT, dict]:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model = PretrainedGAT(
        in_channels=checkpoint.get("in_channels", 19),
        hidden=checkpoint.get("hidden", 64),
        heads1=checkpoint.get("heads1", 4),
        heads2=checkpoint.get("heads2", 2),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def build_base_score_map(raw_feat: np.ndarray, ranked_feat: np.ndarray, gat_scores: np.ndarray) -> dict[str, np.ndarray]:
    factor_combo = (
        0.45 * ranked_feat[:, 2] +
        0.35 * ranked_feat[:, 3] +
        0.10 * (1.0 - ranked_feat[:, 4]) +
        0.10 * (1.0 - ranked_feat[:, 8])
    )
    reversal_combo = (
        0.45 * (1.0 - ranked_feat[:, 2]) +
        0.35 * (1.0 - ranked_feat[:, 3]) +
        0.10 * (1.0 - ranked_feat[:, 4]) +
        0.10 * (1.0 - ranked_feat[:, 8])
    )
    return {
        "gat": gat_scores.astype(np.float32),
        "mom_20d": raw_feat[:, 2].astype(np.float32),
        "mom_60d": raw_feat[:, 3].astype(np.float32),
        "rev_20d": (-raw_feat[:, 2]).astype(np.float32),
        "rev_60d": (-raw_feat[:, 3]).astype(np.float32),
        "factor_combo": factor_combo.astype(np.float32),
        "reversal_combo": reversal_combo.astype(np.float32),
    }


def collect_slice_records(
    model,
    stock_data: dict,
    active_index: dict,
    stock_universe: set[str],
    slices: list[int],
    device,
    top_k: int = 8,
    max_stocks: int = 400,
    seed: int = 42,
) -> list[dict]:
    rng = np.random.RandomState(seed)
    records = []

    model.eval()
    with torch.no_grad():
        for t_idx in slices:
            active = get_active_stocks_fast(active_index, t_idx)
            active = [s for s in active if s in stock_data and s in stock_universe]
            if len(active) < 20:
                continue
            if len(active) > max_stocks:
                active = list(rng.choice(active, size=max_stocks, replace=False))

            raw_feat, ret_arr = compute_features_for_stocks(stock_data, active, t_idx)
            ranked_feat = cross_sectional_rank(raw_feat.copy())
            edge_index, edge_attr = build_corr_graph(stock_data, active, t_idx, top_k=top_k)
            x = torch.tensor(ranked_feat, dtype=torch.float32, device=device)
            gat_scores = model(x, edge_index.to(device), edge_attr.to(device)).cpu().numpy()

            records.append({
                "calendar_idx": int(t_idx),
                "returns": ret_arr.astype(np.float32),
                "scores": build_base_score_map(raw_feat, ranked_feat, gat_scores),
            })

    return records


def summarize_records(records: list[dict], score_name: str, top_frac: float = 0.1) -> dict:
    metrics = {
        "ic": [],
        "rank_acc": [],
        "top10_precision": [],
        "top10_return": [],
        "top10_excess": [],
        "long_short_spread": [],
        "cross_sectional_mean_return": [],
    }

    for record in records:
        scores = record["scores"][score_name]
        returns = record["returns"]
        mean_ret = compute_mean_return(returns)
        metrics["ic"].append(compute_ic(scores, returns))
        metrics["rank_acc"].append(compute_ranking_accuracy(scores, returns))
        metrics["top10_precision"].append(compute_topk_precision(scores, returns, top_frac=top_frac))
        top_ret = compute_topk_return(scores, returns, top_frac=top_frac)
        metrics["top10_return"].append(top_ret)
        metrics["top10_excess"].append(top_ret - mean_ret)
        metrics["long_short_spread"].append(compute_long_short_spread(scores, returns, top_frac=top_frac))
        metrics["cross_sectional_mean_return"].append(mean_ret)

    return {
        "num_slices": len(records),
        **{k: round(float(np.mean(v)), 6) if v else 0.0 for k, v in metrics.items()},
    }


def select_best_baseline_name(val_records: list[dict], candidates: list[str]) -> str:
    best_name = candidates[0]
    best_key = (-999.0, -999.0, -999.0)
    for candidate in candidates:
        summary = summarize_records(val_records, candidate)
        key = (summary["ic"], summary["long_short_spread"], summary["top10_excess"])
        if key > best_key:
            best_key = key
            best_name = candidate
    return best_name


def select_blend_alpha(
    val_records: list[dict], partner_name: str, step: float = 0.1, top_frac: float = 0.1
) -> tuple[float, dict]:
    best_alpha = 1.0
    best_summary = None
    best_key = (-999.0, -999.0, -999.0)

    alpha = 0.0
    while alpha <= 1.000001:
        temp_records = []
        for record in val_records:
            gat_rank = percentile_rank(record["scores"]["gat"])
            partner_rank = percentile_rank(record["scores"][partner_name])
            blend_score = alpha * gat_rank + (1.0 - alpha) * partner_rank
            temp_records.append({
                "returns": record["returns"],
                "scores": {"blend": blend_score},
            })
        summary = summarize_records(temp_records, "blend", top_frac=top_frac)
        key = (summary["ic"], summary["long_short_spread"], summary["top10_excess"])
        if key > best_key:
            best_key = key
            best_alpha = round(alpha, 4)
            best_summary = summary
        alpha += step

    return best_alpha, best_summary or {}


def append_blend_scores(records: list[dict], alpha: float, partner_name: str):
    for record in records:
        gat_rank = percentile_rank(record["scores"]["gat"])
        partner_rank = percentile_rank(record["scores"][partner_name])
        record["scores"]["gat_blend_opt"] = alpha * gat_rank + (1.0 - alpha) * partner_rank


def plot_benchmark_report(report: dict):
    methods = ["gat", "gat_blend_opt", "reversal_combo", "factor_combo", "rev_20d", "mom_20d"]
    labels = {
        "gat": "GAT",
        "gat_blend_opt": "GAT+Factor",
        "reversal_combo": "Reversal Combo",
        "factor_combo": "Factor Combo",
        "rev_20d": "Reversal 20D",
        "mom_20d": "Momentum 20D",
    }
    metrics = [
        ("ic", "Mean IC"),
        ("rank_acc", "Rank Accuracy"),
        ("top10_precision", "Top10 Precision"),
        ("long_short_spread", "Top10-Bottom10 Return"),
    ]

    test_results = report["test"]["results"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    for axis, (field, title) in zip(axes, metrics):
        values = [test_results.get(method, {}).get(field, 0.0) for method in methods]
        axis.bar([labels[m] for m in methods], values, color=["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"])
        axis.set_title(title)
        axis.grid(True, axis="y", alpha=0.25)
        axis.tick_params(axis="x", rotation=15)

    plt.tight_layout()
    fig.savefig(BENCHMARK_PNG, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_benchmark(
    model,
    stock_data: dict,
    active_index: dict,
    stock_universe: set[str],
    val_slices: list[int],
    test_slices: list[int],
    device,
    top_k: int = 8,
    max_stocks: int = 400,
    seed: int = 42,
    blend_step: float = 0.1,
) -> dict:
    val_records = collect_slice_records(
        model, stock_data, active_index, stock_universe, val_slices,
        device=device, top_k=top_k, max_stocks=max_stocks, seed=seed,
    )
    test_records = collect_slice_records(
        model, stock_data, active_index, stock_universe, test_slices,
        device=device, top_k=top_k, max_stocks=max_stocks, seed=seed + 1,
    )

    partner_name = select_best_baseline_name(
        val_records, ["reversal_combo", "rev_20d", "rev_60d", "factor_combo", "mom_20d", "mom_60d"]
    )
    blend_alpha, blend_val_summary = select_blend_alpha(val_records, partner_name=partner_name, step=blend_step)
    append_blend_scores(val_records, blend_alpha, partner_name=partner_name)
    append_blend_scores(test_records, blend_alpha, partner_name=partner_name)

    methods = ["gat", "gat_blend_opt", "reversal_combo", "factor_combo", "rev_20d", "rev_60d", "mom_20d", "mom_60d"]
    report = {
        "selected_blend_alpha": blend_alpha,
        "selected_blend_partner": partner_name,
        "selection_metric": "ic_then_long_short_then_top10_excess_on_validation",
        "val": {
            "num_slices": len(val_records),
            "selected_blend_summary": blend_val_summary,
            "results": {method: summarize_records(val_records, method) for method in methods},
        },
        "test": {
            "num_slices": len(test_records),
            "results": {method: summarize_records(test_records, method) for method in methods},
        },
    }

    with open(BENCHMARK_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    plot_benchmark_report(report)
    return report


def save_training_history(history: list[dict]):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(history, file, ensure_ascii=False, indent=2)


def plot_training_history(history: list[dict]):
    if not history:
        return

    grouped: dict[int, list[dict]] = {}
    for row in history:
        grouped.setdefault(int(row["trial"]), []).append(row)

    fig, axes = plt.subplots(3, 1, figsize=(11, 12), sharex=False)
    plot_specs = [
        ("train_loss", "Train Loss"),
        ("val_ic", "Validation IC"),
        ("val_acc", "Validation Accuracy"),
    ]

    for trial, rows in grouped.items():
        rows = sorted(rows, key=lambda item: item["epoch"])
        epochs = [item["epoch"] for item in rows]
        for axis, (field, title) in zip(axes, plot_specs):
            axis.plot(epochs, [item[field] for item in rows], marker="o", linewidth=1.6, label=f"Trial {trial}")
            axis.set_title(title)
            axis.set_xlabel("Epoch")
            axis.grid(True, alpha=0.25)

    axes[0].set_ylabel("Loss")
    axes[1].set_ylabel("IC")
    axes[2].set_ylabel("Accuracy")
    for axis in axes:
        axis.legend()

    plt.tight_layout()
    fig.savefig(CURVE_FILE, dpi=160, bbox_inches="tight")
    plt.close(fig)


def train(args):
    qlib_dir = args.qlib_dir
    epochs = args.epochs
    output_dir = OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    update_progress(0, epochs, 0.0, 0.0, 0.0, status="starting")

    logger.info("=== GAT Pre-trained Model Training ===")
    logger.info(f"qlib dir: {qlib_dir}")
    logger.info(f"epochs: {epochs}")

    # 1. 加载数据
    logger.info("Loading calendar and instruments...")
    calendar = load_calendar(qlib_dir)
    cal_len = len(calendar)
    instruments = parse_instruments(qlib_dir, "all.txt")
    logger.info(f"Calendar: {cal_len} days, Instruments: {len(instruments)} stocks")

    train_start = next(i for i, d in enumerate(calendar) if d >= "2016-01-01")
    train_end = next(i for i, d in enumerate(calendar) if d >= "2023-01-01") - 1
    val_start = train_end + 1
    test_start = next(i for i, d in enumerate(calendar) if d >= "2024-07-01")
    val_end = test_start - 1
    try:
        test_end = next(i for i, d in enumerate(calendar) if d >= "2026-01-01") - 1
    except StopIteration:
        test_end = len(calendar) - 21

    logger.info(f"Train: {calendar[train_start]} ~ {calendar[train_end]} (idx {train_start}~{train_end})")
    logger.info(f"Val:   {calendar[val_start]} ~ {calendar[val_end]} (idx {val_start}~{val_end})")
    logger.info(f"Test:  {calendar[test_start]} ~ {calendar[test_end]} (idx {test_start}~{test_end})")

    logger.info("Loading stock data...")
    stock_data = load_all_stocks(qlib_dir, instruments, calendar)
    logger.info(f"Loaded {len(stock_data)} stocks")

    # 筛选训练可用股票
    train_stocks = set(filter_stocks_with_data(stock_data, instruments, train_start, train_end))
    logger.info(f"Stocks with sufficient training data: {len(train_stocks)}")

    if len(train_stocks) < 50:
        logger.error("Too few stocks with data, cannot train")
        return

    # 2. 采样时间切片
    time_step = args.time_step
    train_slices = list(range(train_start + 60, train_end - 20, time_step))
    val_slices = list(range(val_start + 60, val_end - 20, time_step))
    test_slices = list(range(test_start + 60, test_end - 20, time_step))
    logger.info(f"Train time slices: {len(train_slices)}, Val time slices: {len(val_slices)}, Test time slices: {len(test_slices)}")

    # 预建活跃股票索引
    logger.info("Building active stock index...")
    all_range_start = min(train_slices)
    all_range_end = max(test_slices)
    active_index = build_active_index(instruments, all_range_start, all_range_end)
    logger.info(f"Active index built: {len(active_index)} calendar entries")

    # 3. 训练
    in_channels = 19
    device = torch.device("cpu")

    best_model_state = None
    best_val_score = -999
    best_epoch = 0
    best_metrics = {}
    history = []

    top_k = args.top_k

    for trial in range(args.trials):
        logger.info(f"\n--- Trial {trial + 1}/{args.trials} ---")
        trial_seed = args.seed + trial
        np.random.seed(trial_seed)
        torch.manual_seed(trial_seed)
        model = PretrainedGAT(in_channels=in_channels).to(device)
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        trial_best_val_score = -999
        epochs_without_improvement = 0

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss = 0
            epoch_slices = 0

            # 前 5 个 epoch 学习率 warmup（从 0.1x 到 1.0x）
            if epoch <= 5:
                warmup_factor = 0.1 + 0.9 * (epoch / 5)
                for pg in optimizer.param_groups:
                    pg['lr'] = args.lr * warmup_factor

            # 随机采样训练切片（每个 epoch 最多 sample_per_epoch 个）
            sample_count = min(args.sample_per_epoch, len(train_slices))
            sampled = np.random.choice(train_slices, size=sample_count, replace=False)

            for t_idx in sampled:
                # 确定该时间点的活跃股票
                active = get_active_stocks_fast(active_index, t_idx)
                active = [s for s in active if s in stock_data and s in train_stocks]
                if len(active) < 10:
                    continue

                # 采样控制：股票太多时随机采样，避免相关矩阵过大
                max_stocks = args.max_stocks_per_slice
                if len(active) > max_stocks:
                    active = list(np.random.choice(active, size=max_stocks, replace=False))

                # 计算特征
                feat_arr, ret_arr = compute_features_for_stocks(stock_data, active, t_idx)

                # 截面排名标准化（保留相对排序）
                feat_arr = cross_sectional_rank(feat_arr)

                # 构建图
                edge_index, edge_attr = build_corr_graph(stock_data, active, t_idx, top_k=top_k)

                x = torch.tensor(feat_arr, dtype=torch.float32)
                scores = model(x, edge_index, edge_attr)

                loss = ranking_loss(scores, ret_arr)
                if loss.requires_grad:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                epoch_loss += loss.item()
                epoch_slices += 1

            scheduler.step()

            avg_loss = epoch_loss / max(epoch_slices, 1)

            # 验证
            val_summary = validate(
                model, stock_data, active_index, train_stocks, val_slices, device, top_k=top_k
            )
            val_ic = val_summary["ic"]
            val_acc = val_summary["rank_acc"]
            val_top10_excess = val_summary["top10_excess"]
            val_long_short = val_summary["long_short_spread"]
            val_score = val_summary["selection_score"]

            if epoch % 5 == 0 or epoch == epochs:
                logger.info(
                    f"Trial {trial+1} Epoch {epoch}/{epochs} | "
                    f"Loss: {avg_loss:.6f} | Val IC: {val_ic:.4f} | "
                    f"Val Top10Excess: {val_top10_excess:.4f} | Val L/S: {val_long_short:.4f} | "
                    f"Val Score: {val_score:.4f}"
                )

            update_progress(
                epoch, epochs, avg_loss, val_ic, val_acc,
                status="training",
                trial=trial + 1,
                val_top10_excess=round(float(val_top10_excess), 6),
                val_long_short_spread=round(float(val_long_short), 6),
                val_selection_score=round(float(val_score), 6),
            )
            history.append({
                "trial": trial + 1,
                "epoch": epoch,
                "train_loss": round(float(avg_loss), 6),
                "val_ic": round(float(val_ic), 6),
                "val_acc": round(float(val_acc), 6),
                "val_top10_excess": round(float(val_top10_excess), 6),
                "val_long_short_spread": round(float(val_long_short), 6),
                "val_selection_score": round(float(val_score), 6),
                "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
            })
            save_training_history(history)

            if val_score > best_val_score:
                best_val_score = val_score
                best_epoch = epoch
                best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
                best_metrics = {
                    "trial": trial + 1,
                    "epoch": epoch,
                    "train_loss": avg_loss,
                    "val_ic": val_ic,
                    "val_acc": val_acc,
                    "val_top10_excess": val_top10_excess,
                    "val_long_short_spread": val_long_short,
                    "val_selection_score": val_score,
                }

            if val_score > trial_best_val_score:
                trial_best_val_score = val_score
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= args.patience:
                    logger.info(
                        f"Trial {trial + 1} early stopped at epoch {epoch} "
                        f"(patience={args.patience}, best_val_score={trial_best_val_score:.4f})"
                    )
                    break

    # 4. 保存最优模型
    if best_model_state is None:
        raise RuntimeError("Training finished without a valid model checkpoint")

    logger.info(f"\n=== Training Complete ===")
    logger.info(f"Best Val Selection Score: {best_val_score:.4f} at epoch {best_epoch}")
    logger.info(f"Best metrics: {best_metrics}")

    # 保存模型
    model_path = os.path.join(output_dir, "gat_pretrained.pt")
    torch.save({
        "model_state_dict": best_model_state,
        "in_channels": in_channels,
        "hidden": 64,
        "heads1": 4,
        "heads2": 2,
        "feature_names": [
            "ret_5d", "ret_10d", "ret_20d", "ret_60d",
            "vol_20d", "vol_60d", "rsi_14", "macd_signal",
            "max_dd_20d", "max_dd_60d", "downside_risk",
            "tail_risk_5pct", "trend_slope", "log_amount",
            "vol_change", "price_vs_vwap", "amplitude",
            "price_volume_corr", "xsec_rank",
        ],
        "training_metrics": best_metrics,
        "trained_at": datetime.now().isoformat(),
        "train_period": f"{calendar[train_start]} ~ {calendar[train_end]}",
        "val_period": f"{calendar[val_start]} ~ {calendar[val_end]}",
        "num_stocks": len(train_stocks),
    }, model_path)
    logger.info(f"Model saved to {model_path}")

    # 保存配置
    config_path = os.path.join(output_dir, "gat_training_config.json")
    with open(config_path, "w") as f:
        json.dump({
            "epochs": epochs,
            "learning_rate": args.lr,
            "time_step": time_step,
            "top_k": top_k,
            "num_stocks": len(train_stocks),
            "train_period": f"{calendar[train_start]} ~ {calendar[train_end]}",
            "val_period": f"{calendar[val_start]} ~ {calendar[val_end]}",
            "selection_metric": "ic_plus_top10_excess_plus_long_short",
            "best_metrics": best_metrics,
            "trained_at": datetime.now().isoformat(),
        }, f, indent=2, ensure_ascii=False)
    logger.info(f"Config saved to {config_path}")

    plot_training_history(history)
    logger.info(f"Training curves saved to {CURVE_FILE}")

    if not args.skip_benchmark:
        benchmark_model = PretrainedGAT(in_channels=in_channels).to(device)
        benchmark_model.load_state_dict(best_model_state)
        benchmark_model.eval()
        benchmark = run_benchmark(
            model=benchmark_model,
            stock_data=stock_data,
            active_index=active_index,
            stock_universe=train_stocks,
            val_slices=val_slices,
            test_slices=test_slices,
            device=device,
            top_k=top_k,
            max_stocks=args.benchmark_max_stocks,
            seed=args.seed,
            blend_step=args.blend_step,
        )
        logger.info(
            "Benchmark complete | selected blend alpha=%.2f | test GAT IC=%.4f | blend IC=%.4f",
            benchmark["selected_blend_alpha"],
            benchmark["test"]["results"]["gat"]["ic"],
            benchmark["test"]["results"]["gat_blend_opt"]["ic"],
        )

    # 清理进度文件
    update_progress(
        best_epoch,
        epochs,
        best_metrics.get("train_loss", 0.0),
        best_metrics.get("val_ic", 0.0),
        best_metrics.get("val_acc", 0.0),
        status="completed",
        best_trial=best_metrics.get("trial"),
        val_top10_excess=round(float(best_metrics.get("val_top10_excess", 0.0)), 6),
        val_long_short_spread=round(float(best_metrics.get("val_long_short_spread", 0.0)), 6),
        val_selection_score=round(float(best_metrics.get("val_selection_score", 0.0)), 6),
    )

    return model_path


def validate(model, stock_data, active_index, train_stocks, val_slices, device,
             max_stocks=200, top_k=8):
    model.eval()
    metrics = {
        "ic": [],
        "rank_acc": [],
        "top10_excess": [],
        "long_short_spread": [],
        "top10_return": [],
    }

    # 固定随机种子，确保验证指标跨 epoch 可比
    val_rng = np.random.RandomState(42)
    sample_count = min(20, len(val_slices))
    sampled = val_rng.choice(val_slices, size=sample_count, replace=False)

    with torch.no_grad():
        for t_idx in sampled:
            active = get_active_stocks_fast(active_index, t_idx)
            active = [s for s in active if s in stock_data and s in train_stocks]
            if len(active) < 10:
                continue

            if len(active) > max_stocks:
                active = list(val_rng.choice(active, size=max_stocks, replace=False))

            feat_arr, ret_arr = compute_features_for_stocks(stock_data, active, t_idx)
            feat_arr = cross_sectional_rank(feat_arr)

            edge_index, edge_attr = build_corr_graph(stock_data, active, t_idx, top_k=top_k)
            x = torch.tensor(feat_arr, dtype=torch.float32)
            scores = model(x, edge_index, edge_attr).numpy()

            mean_ret = compute_mean_return(ret_arr)
            metrics["ic"].append(compute_ic(scores, ret_arr))
            metrics["rank_acc"].append(compute_ranking_accuracy(scores, ret_arr))
            top_ret = compute_topk_return(scores, ret_arr)
            metrics["top10_return"].append(top_ret)
            metrics["top10_excess"].append(top_ret - mean_ret)
            metrics["long_short_spread"].append(compute_long_short_spread(scores, ret_arr))

    if not metrics["ic"]:
        return {
            "ic": 0.0,
            "rank_acc": 0.0,
            "top10_excess": 0.0,
            "long_short_spread": 0.0,
            "top10_return": 0.0,
            "selection_score": 0.0,
        }

    summary = {
        key: float(np.mean(values)) if values else 0.0
        for key, values in metrics.items()
    }
    summary["selection_score"] = compute_selection_score(summary)
    return summary


def evaluate_only(args):
    qlib_dir = args.qlib_dir
    logger.info("=== GAT Benchmark Only ===")
    calendar = load_calendar(qlib_dir)
    instruments = parse_instruments(qlib_dir, "all.txt")
    stock_data = load_all_stocks(qlib_dir, instruments, calendar)

    train_start = next(i for i, d in enumerate(calendar) if d >= "2016-01-01")
    train_end = next(i for i, d in enumerate(calendar) if d >= "2023-01-01") - 1
    val_start = train_end + 1
    test_start = next(i for i, d in enumerate(calendar) if d >= "2024-07-01")
    val_end = test_start - 1
    try:
        test_end = next(i for i, d in enumerate(calendar) if d >= "2026-01-01") - 1
    except StopIteration:
        test_end = len(calendar) - 21

    stock_universe = set(filter_stocks_with_data(stock_data, instruments, train_start, train_end))
    val_slices = list(range(val_start + 60, val_end - 20, args.time_step))
    test_slices = list(range(test_start + 60, test_end - 20, args.time_step))
    active_index = build_active_index(instruments, min(val_slices), max(test_slices))

    model, checkpoint = load_model_checkpoint(os.path.join(OUTPUT_DIR, "gat_pretrained.pt"))
    report = run_benchmark(
        model=model,
        stock_data=stock_data,
        active_index=active_index,
        stock_universe=stock_universe,
        val_slices=val_slices,
        test_slices=test_slices,
        device=torch.device("cpu"),
        top_k=args.top_k,
        max_stocks=args.benchmark_max_stocks,
        seed=args.seed,
        blend_step=args.blend_step,
    )
    logger.info("Benchmark report saved to %s", BENCHMARK_FILE)
    logger.info("Benchmark chart saved to %s", BENCHMARK_PNG)
    logger.info("Model trained_at: %s", checkpoint.get("trained_at", "unknown"))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GAT pre-trained model on qlib data")
    parser.add_argument("--qlib-dir", default=QLIB_DIR, help="qlib data directory")
    parser.add_argument("--epochs", type=int, default=80, help="Training epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--time-step", type=int, default=20, help="Sample every N trading days")
    parser.add_argument("--sample-per-epoch", type=int, default=60, help="Time slices per epoch")
    parser.add_argument("--max-stocks-per-slice", type=int, default=800,
                        help="Max stocks sampled per time slice for correlation graph")
    parser.add_argument("--trials", type=int, default=3, help="Random initialization trials")
    parser.add_argument("--top-k", type=int, default=8, help="Top-K correlation neighbors")
    parser.add_argument("--patience", type=int, default=10, help="Early stop patience per trial")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--benchmark-max-stocks", type=int, default=400, help="Max stocks per slice during benchmark")
    parser.add_argument("--blend-step", type=float, default=0.1, help="Alpha grid step for GAT-factor blend search")
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip post-training benchmark")
    parser.add_argument("--evaluate-only", action="store_true", help="Only run benchmark on existing checkpoint")
    args = parser.parse_args()

    start = time.time()
    try:
        if args.evaluate_only:
            evaluate_only(args)
        else:
            train(args)
        elapsed = time.time() - start
        logger.info(f"Total training time: {elapsed / 60:.1f} minutes")
    except Exception as exc:
        logger.exception("GAT training failed")
        update_progress(0, args.epochs, 0.0, 0.0, 0.0, status="failed", error=str(exc))
        raise
