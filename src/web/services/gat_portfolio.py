"""GAT 图注意力网络 — 多股票组合权重分配

在线训练：用选定时间段的全部日线数据训练 GAT
推理输出：N 只股票的组合权重（和为 1，单票 ≤ 40%）
"""

import io
import os
import base64
import logging
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


# ─────────────────── 1. 节点特征计算 ───────────────────

def compute_node_features(dfs: dict[str, pd.DataFrame]) -> np.ndarray:
    """
    为每只股票计算 ~20 维技术因子特征

    Args:
        dfs: {ticker: DataFrame(OHLCV)}

    Returns:
        features: ndarray (N, F)
    """
    tickers = list(dfs.keys())
    features = []

    for ticker in tickers:
        df = dfs[ticker].copy()
        close = df["Close"].values
        high = df["High"].values
        low = df["Low"].values
        volume = df["Volume"].values.astype(float)
        prev = np.concatenate([[close[0]], close[:-1]])
        ret = (close - prev) / np.where(prev == 0, 1, prev)
        ret[0] = 0

        feat = []

        # 收益率统计 (4)
        feat.append(np.mean(ret))
        feat.append(np.std(ret))
        from scipy.stats import skew, kurtosis
        feat.append(skew(ret))
        feat.append(kurtosis(ret))

        # 风险指标 (3)
        cum = np.cumprod(1 + ret)
        peak = np.maximum.accumulate(cum)
        dd = (cum - peak) / peak
        feat.append(np.min(dd))  # 最大回撤
        feat.append(np.std(ret[-20:]) * np.sqrt(252))  # 20日年化波动率
        down_ret = ret[ret < 0]
        feat.append(np.std(down_ret) * np.sqrt(252) if len(down_ret) > 0 else 0)  # 下行风险

        # 动量 (3)
        for w in [5, 20, 60]:
            if len(close) > w:
                feat.append(close[-1] / close[-w] - 1)
            else:
                feat.append(0)

        # RSI 14 (1)
        delta = np.diff(close)
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        avg_gain = np.mean(gain[-14:]) if len(gain) >= 14 else np.mean(gain)
        avg_loss = np.mean(loss[-14:]) if len(loss) >= 14 else np.mean(loss)
        rs = avg_gain / avg_loss if avg_loss != 0 else 100
        feat.append(100 - 100 / (1 + rs))

        # MACD 信号 (1)
        ema12 = _ema(close, 12)
        ema26 = _ema(close, 26)
        macd = ema12 - ema26
        signal = _ema(macd, 9)
        feat.append(1 if macd[-1] > signal[-1] else -1)

        # 流动性 (1)
        feat.append(np.log1p(np.mean(volume[-20:])))

        # 趋势斜率 (1): 近 20 日收盘价线性回归斜率
        if len(close) >= 20:
            x = np.arange(20)
            y = close[-20:]
            slope = np.polyfit(x, y, 1)[0]
            feat.append(slope / close[-1])
        else:
            feat.append(0)

        # 平均换手幅度 (1)
        daily_range = (high - low) / np.where(low == 0, 1, low)
        feat.append(np.mean(daily_range[-20:]))

        # 成交量变化率 (1)
        vol_ma = np.mean(volume[-20:])
        vol_ma_prev = np.mean(volume[-40:-20]) if len(volume) >= 40 else vol_ma
        feat.append(vol_ma / vol_ma_prev - 1 if vol_ma_prev > 0 else 0)

        # 近 5 日收益率 (3)
        for d in [1, 3, 5]:
            if len(close) > d:
                feat.append(close[-1] / close[-d] - 1)
            else:
                feat.append(0)

        # 尾部风险: 负收益 5% 分位数 (1)
        if len(ret) > 20:
            feat.append(np.percentile(ret[-60:], 5))
        else:
            feat.append(0)

        features.append(feat)

    arr = np.array(features, dtype=np.float32)
    # 标准化
    mean = arr.mean(axis=0, keepdims=True)
    std = arr.std(axis=0, keepdims=True)
    std[std == 0] = 1
    arr = (arr - mean) / std
    # 处理 NaN
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    return arr


def _ema(data: np.ndarray, span: int) -> np.ndarray:
    """指数移动平均"""
    alpha = 2 / (span + 1)
    ema = np.zeros_like(data)
    ema[0] = data[0]
    for i in range(1, len(data)):
        ema[i] = alpha * data[i] + (1 - alpha) * ema[i - 1]
    return ema


# ─────────────────── 2. 邻接矩阵构建 ───────────────────

def build_adjacency_matrix(dfs: dict[str, pd.DataFrame], top_k: int = 5) -> np.ndarray:
    """
    构建股票间 Pearson 相关性邻接矩阵，Top-K 稀疏化

    Args:
        dfs: {ticker: DataFrame}
        top_k: 每只股票保留最强的 K 条边

    Returns:
        adj: ndarray (N, N), 值在 [0, 1]
    """
    tickers = list(dfs.keys())
    n = len(tickers)
    returns = {}
    for t in tickers:
        close = dfs[t]["Close"].values
        r = np.diff(close) / np.where(close[:-1] == 0, 1, close[:-1])
        returns[t] = r

    min_len = min(len(v) for v in returns.values())

    corr = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            ri = returns[tickers[i]][-min_len:]
            rj = returns[tickers[j]][-min_len:]
            if np.std(ri) == 0 or np.std(rj) == 0:
                corr[i, j] = 0
            else:
                corr[i, j] = np.corrcoef(ri, rj)[0, 1]

    # 转为非负相似度
    adj = (corr + 1) / 2  # [-1,1] → [0,1]

    # Top-K 稀疏化
    for i in range(n):
        row = adj[i].copy()
        row[i] = 0  # 去掉自环
        if top_k < n - 1:
            threshold = np.sort(row)[-top_k]
            adj[i][row < threshold] = 0
        adj[i][i] = 1  # 保留自环

    return adj.astype(np.float32)


# ─────────────────── 3. GAT 模型 ───────────────────

class GATLayer(nn.Module):
    """单头 GAT 层"""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.W = nn.Linear(in_features, out_features, bias=False)
        self.a = nn.Parameter(torch.zeros(2 * out_features, 1))
        nn.init.xavier_uniform_(self.a)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, F_in)
            adj: (N, N) 邻接矩阵
        Returns:
            out: (N, F_out)
        """
        h = self.W(x)  # (N, F_out)
        n = h.size(0)

        # 计算注意力系数
        a_input = torch.zeros(n, n, 2 * h.size(1), device=h.device)
        for i in range(n):
            for j in range(n):
                a_input[i, j] = torch.cat([h[i], h[j]])

        e = F.leaky_relu(torch.matmul(a_input, self.a).squeeze(-1), 0.2)  # (N, N)

        # 掩码：只保留邻接矩阵中非零的边
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)

        out = torch.matmul(attention, h)
        return out


class MultiHeadGATLayer(nn.Module):
    """多头 GAT 层"""

    def __init__(self, in_features: int, out_features: int, n_heads: int):
        super().__init__()
        self.heads = nn.ModuleList([
            GATLayer(in_features, out_features) for _ in range(n_heads)
        ])

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        return torch.cat([head(x, adj) for head in self.heads], dim=-1)


class GATPortfolio(nn.Module):
    """GAT 组合权重模型

    约束：min_weight <= w_i <= max_weight, sum(w) = 1
    """

    def __init__(self, in_features: int, hidden1: int = 32, hidden2: int = 16,
                 heads1: int = 4, heads2: int = 2,
                 max_weight: float = 0.55, min_weight: float = 0.02):
        super().__init__()
        self.max_weight = max_weight
        self.min_weight = min_weight
        self.gat1 = MultiHeadGATLayer(in_features, hidden1, heads1)
        self.gat2 = MultiHeadGATLayer(hidden1 * heads1, hidden2, heads2)
        # 跳过连接：原始特征 + GAT 输出 → readout
        self.readout = nn.Linear(hidden2 * heads2 + in_features, 1)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.gat1(x, adj))
        h = F.elu(self.gat2(h, adj))
        h = self.dropout(h)
        # 拼接原始特征，保留个体差异
        h_combined = torch.cat([h, x], dim=-1)
        scores = self.readout(h_combined).squeeze(-1)  # (N,)

        # 标准化分数后用指数映射，产生强差异化权重
        # 先减均值除标准差，再用 exp(score * 3) 让小差异变成大权重差异
        s_norm = (scores - scores.mean()) / (scores.std() + 1e-8)
        raw = torch.exp(s_norm * 2.5)
        weights = raw / raw.sum()

        # 投影到 [min_weight, max_weight] 单纯形
        weights = self._project_box_simplex(weights, self.min_weight, self.max_weight)
        return weights

    @staticmethod
    def _project_box_simplex(v: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        """投影到 {lo <= w_i <= hi, sum(w) = 1}

        裁剪 + 归一化，保留原始比例差异
        """
        w = torch.clamp(v, lo, hi)
        w = w / w.sum()
        return w


# ─────────────────── 4. 在线训练 ───────────────────

def train_gat(
    dfs: dict[str, pd.DataFrame],
    epochs: int = 300,
    lr: float = 0.005,
    max_weight: float = 0.55,
) -> tuple[GATPortfolio, dict]:
    """
    在线训练 GAT 并返回模型和初始权重

    改进：
    - 滚动窗口夏普比率（避免全局均值抹掉信号）
    - 多目标：夏普 + 回撤惩罚 + 分散度
    - 学习率衰减
    - 多次随机初始化取最优
    """
    tickers = list(dfs.keys())
    n = len(tickers)

    features = compute_node_features(dfs)
    adj = build_adjacency_matrix(dfs, top_k=min(5, n - 1))

    # 构建各股收益率矩阵（对齐长度）
    min_len = min(len(dfs[t]) for t in tickers)
    returns_matrix = np.zeros((min_len, n), dtype=np.float32)
    for i, t in enumerate(tickers):
        close = dfs[t]["Close"].values[-min_len:]
        prev = np.concatenate([[close[0]], close[:-1]])
        ret = (close - prev) / np.where(prev == 0, 1, prev)
        ret[0] = 0
        returns_matrix[:, i] = ret

    x = torch.tensor(features, dtype=torch.float32)
    adj_t = torch.tensor(adj, dtype=torch.float32)
    returns_t = torch.tensor(returns_matrix, dtype=torch.float32)

    in_features = features.shape[1]

    # 多次随机初始化，取最优
    best_model = None
    best_sharpe = -999
    best_info = None

    for trial in range(3):
        model = GATPortfolio(in_features, max_weight=max_weight, min_weight=0.02)
        # 不同初始化
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        loss_history = []
        trial_best_sharpe = -999

        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()

            weights = model(x, adj_t)  # (N,)

            # 组合日收益率
            port_ret = torch.matmul(returns_t, weights)  # (T,)

            # === 多窗口夏普比率 ===
            window_sizes = [20, 60, 120]
            sharpe_sum = 0
            for ws in window_sizes:
                if len(port_ret) >= ws:
                    for start in range(0, len(port_ret) - ws, ws):
                        chunk = port_ret[start:start + ws]
                        mean_r = chunk.mean()
                        std_r = chunk.std()
                        if std_r > 1e-8:
                            sharpe_sum += mean_r / std_r
            sharpe_avg = sharpe_sum / max(len(port_ret) // 20, 1)

            # === 回撤惩罚 ===
            cum_ret = torch.cumprod(1 + port_ret, dim=0)
            peak = cum_ret[0]
            peak_vals = []
            for val in cum_ret:
                peak = torch.maximum(peak, val)
                peak_vals.append(peak)
            peak = torch.stack(peak_vals)
            drawdown = (cum_ret - peak) / peak
            max_dd = drawdown.min()  # 负数，例如 -0.20

            # === 组合损失（只用 Sharpe + 回撤，不加熵正则）===
            loss = (
                -sharpe_avg * 10                  # 最大化夏普
                - max_dd * 5                      # 惩罚回撤（max_dd<0，-max_dd>0 = 惩罚）
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            loss_history.append(loss.item())

            if (epoch + 1) % 100 == 0:
                w = weights.detach().numpy()
                logger.info(
                    f"GAT Trial {trial+1} Epoch {epoch+1}/{epochs}, "
                    f"SharpeWindow={sharpe_avg.item():.4f}, MaxDD={max_dd.item():.2%}, "
                    f"Weights={dict(zip(tickers, [f'{v:.2%}' for v in w]))}"
                )

            # 记录本 trial 最优
            if -loss.item() > trial_best_sharpe:
                trial_best_sharpe = -loss.item()

        # 选本 trial 最后一轮的权重评估
        model.eval()
        with torch.no_grad():
            final_weights = model(x, adj_t).numpy()
            final_port_ret = torch.matmul(returns_t, torch.tensor(final_weights))
            final_sharpe = (
                final_port_ret.mean() / final_port_ret.std() * torch.sqrt(torch.tensor(252.0))
                if final_port_ret.std() > 1e-8 else torch.tensor(0.0)
            )

        if final_sharpe.item() > best_sharpe:
            best_sharpe = final_sharpe.item()
            best_model = model
            best_info = {
                "weights": {tickers[i]: float(final_weights[i]) for i in range(n)},
                "loss_history": loss_history,
                "final_sharpe": float(final_sharpe.item()),
                "trial": trial + 1,
            }

    return best_model, best_info


# ─────────────────── 5. 权重饼图生成 ───────────────────

def generate_weight_pie_chart(
    weights: dict[str, float],
    title: str = "Portfolio Weights",
    round_num: Optional[int] = None,
) -> str:
    """
    生成权重饼图，返回 base64 编码 PNG

    Args:
        weights: {ticker: weight}
        title: 图表标题
        round_num: 轮次编号（可选）

    Returns:
        base64 编码的 PNG 图片字符串
    """
    tickers = list(weights.keys())
    values = [weights[t] for t in tickers]
    labels = [f"{t}\n{v:.1%}" for t, v in zip(tickers, values)]

    # 颜色方案
    colors = plt.cm.Set3(np.linspace(0, 1, len(tickers)))

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    wedges, texts, autotexts = ax.pie(
        values,
        labels=None,
        autopct="%1.2f%%",
        startangle=90,
        colors=colors,
        wedgeprops=dict(width=0.7, edgecolor="white", linewidth=2),
    )

    # 图例标明权重
    legend_labels = [f"{t}: {v:.2%}" for t, v in zip(tickers, values)]
    ax.legend(
        wedges, legend_labels,
        title="Stock Weights",
        loc="center left",
        bbox_to_anchor=(1, 0, 0.5, 1),
        fontsize=10,
    )

    display_title = title
    if round_num is not None:
        display_title = f"Round {round_num} — {title}"
    ax.set_title(display_title, fontsize=14, fontweight="bold", pad=20)

    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)

    img_b64 = base64.b64encode(buf.read()).decode("utf-8")
    return img_b64


# ─────────────────── 6. 数据加载工具 ───────────────────

def get_stock_names(tickers: list[str], data_dir: str) -> dict[str, str]:
    """
    从 CSV 文件名解析股票中文名

    文件名格式：中文名_sh_600519.csv

    Returns:
        {ticker: 中文名} 如 {"600519.sh": "贵州茅台"}
    """
    name_map = {}
    for f in os.listdir(data_dir):
        if not f.endswith(".csv"):
            continue
        parts = f.replace(".csv", "").split("_")
        if len(parts) >= 3:
            market = parts[-2].lower()
            code = parts[-1]
            t = f"{code}.{market}"
            # 中文名是除了最后两段之外的部分
            cn_name = "_".join(parts[:-2])
            name_map[t] = cn_name
    return {t: name_map.get(t, t) for t in tickers}


def load_stock_data(
    tickers: list[str],
    data_dir: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> dict[str, pd.DataFrame]:
    """
    从 test_data 目录加载 A 股日线数据

    Args:
        tickers: 股票代码列表 (如 ["600519.sh", "000001.sz"])
        data_dir: 数据目录路径
        start_date: 起始日期过滤 (可选)
        end_date: 结束日期过滤 (可选)

    Returns:
        {ticker: DataFrame}
    """
    # 扫描目录，建立 ticker → 文件名映射
    file_map = {}
    for f in os.listdir(data_dir):
        if not f.endswith(".csv"):
            continue
        # 格式：中文名_sh_600519.csv 或 中文名_sz_002594.csv
        parts = f.replace(".csv", "").split("_")
        if len(parts) >= 3:
            market = parts[-2].lower()  # sh / sz
            code = parts[-1]            # 600519
            t = f"{code}.{market}"      # 600519.sh
            file_map[t] = os.path.join(data_dir, f)

    result = {}
    for ticker in tickers:
        filepath = file_map.get(ticker)
        if not filepath or not os.path.isfile(filepath):
            raise FileNotFoundError(f"找不到 {ticker} 的数据文件")

        df = pd.read_csv(filepath, parse_dates=["Date"])
        if start_date:
            df = df[df["Date"] >= start_date]
        if end_date:
            df = df[df["Date"] <= end_date]

        if len(df) < 60:
            logger.warning(f"{ticker} 数据仅 {len(df)} 行，可能影响分析精度")

        result[ticker] = df.reset_index(drop=True)

    return result
