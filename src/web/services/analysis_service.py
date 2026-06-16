"""鍗曡偂绁ㄥ垎鏋愭湇鍔?- 瀛愯繘绋嬮殧绂诲皝瑁?TradingAgentsGraph"""

import asyncio
import csv
import json
import multiprocessing
import os
import sys
import threading
import time
from datetime import datetime
from typing import Optional

from web.config import AnalysisConfig
from web.services.report_utils import prepend_model_header
from web.services.task_manager import TaskManager, TaskStatus
from web.storage.models import ResultRecord


def _deep_merge(base: dict, update: dict):
    """閫掑綊娣卞悎骞跺瓧鍏革紝涓嶄涪澶卞祵濂楀瓧娈?"""
    for key, value in update.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def _run_analysis_subprocess(
    ticker: str,
    trade_date: str,
    config_dict: dict,
    selected_analysts: list,
    progress_queue: multiprocessing.Queue,
    cancel_event: multiprocessing.Event,
    depth: int = 1,
):
    """
    Run TradingAgentsGraph.propagate() in a subprocess and stream progress events back.
    """
    try:
        # Fix Windows GBK encoding issue with Unicode characters
        import sys
        if sys.platform == 'win32':
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
            sys.stderr.reconfigure(encoding='utf-8', errors='replace')

        progress_queue.put({"type": "init", "ticker": ticker})

        # 璁剧疆宸ヤ綔鐩綍涓洪」鐩牴鐩綍锛岀‘淇?import 姝ｇ‘
        project_dir = config_dict.get("project_dir", os.path.dirname(os.path.dirname(__file__)))
        os.chdir(project_dir)
        if project_dir not in sys.path:
            sys.path.insert(0, project_dir)

        from tradingagents.dataflows.config import set_config
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        # 鍦ㄥ瓙杩涚▼涓缃叏灞€閰嶇疆锛堝畨鍏ㄧ殑锛屽洜涓鸿繘绋嬮殧绂伙級
        set_config(config_dict)

        # Create the analysis graph.
        graph = TradingAgentsGraph(
            selected_analysts=selected_analysts,
            debug=True,
            config=config_dict,
        )

        progress_queue.put({"type": "agent_start", "ticker": ticker, "agent": "初始化分析图"})

        # Stage name mapping for progress logs.
        stage_names = {
            "Market Analyst": "市场分析师 - 生成市场报告...",
            "Social Analyst": "社交分析师 - 生成舆情报告...",
            "News Analyst": "新闻分析师 - 生成新闻报告...",
            "Fundamentals Analyst": "基本面分析师 - 生成基本面报告...",
            "Msg Clear Market": "市场分析师 - 清理消息",
            "Msg Clear Social": "社交分析师 - 清理消息",
            "Msg Clear News": "新闻分析师 - 清理消息",
            "Msg Clear Fundamentals": "基本面分析师 - 清理消息",
            "tools_market": "市场分析师 - 获取数据...",
            "tools_social": "社交分析师 - 获取数据...",
            "tools_news": "新闻分析师 - 获取数据...",
            "tools_fundamentals": "基本面分析师 - 获取数据...",
            "Bull Researcher": "多头研究员 - 看多辩论...",
            "Bear Researcher": "空头研究员 - 看空辩论...",
            "Research Manager": "研究经理 - 综合投资计划...",
            "Trader": "交易员 - 生成交易方案...",
            "Risky Analyst": "激进分析师 - 风险辩论...",
            "Safe Analyst": "保守分析师 - 风险辩论...",
            "Neutral Analyst": "中性分析师 - 风险辩论...",
            "Risk Judge": "风控裁决 - 最终决策...",
        }

        # 浣跨敤 stream 妯″紡鑾峰彇姣忎釜闃舵杩涘害
        from tradingagents.graph.propagation import Propagator
        propagator = Propagator()
        init_state = propagator.create_initial_state(ticker, trade_date, depth=depth)

        # 浠庢湰鍦?CSV 璇诲彇 trade_date 褰撳ぉ鐨勬敹鐩樹环
        current_price = ""
        csv_path = config_dict.get("local_csv_path", "")
        if csv_path and os.path.isfile(csv_path):
            try:
                import pandas as pd
                df = pd.read_csv(csv_path)
                date_col = None
                for col in df.columns:
                    if col.lower() in ('date', 'datetime', 'timestamp'):
                        date_col = col
                        break
                if date_col:
                    df[date_col] = pd.to_datetime(df[date_col])
                    row = df[df[date_col] == pd.Timestamp(trade_date)]
                    if row.empty:
                        row = df[df[date_col] <= pd.Timestamp(trade_date)].tail(1)
                    if not row.empty:
                        for price_col in ['Close', 'close', 'Adj Close', 'adj close']:
                            if price_col in row.columns:
                                current_price = str(round(float(row[price_col].iloc[0]), 2))
                                break
            except Exception:
                pass
        init_state["current_price"] = current_price

        args = propagator.get_graph_args()

        # 浣跨敤 updates 妯″紡鑾峰彇鑺傜偣鍚嶏紙鐢ㄤ簬杩涘害鏃ュ織锛?        # 鍚屾椂鐢ㄦ繁鍚堝苟绱Н鎵€鏈夎妭鐐硅緭鍑?
        stream_args = {"config": args.get("config", {"recursion_limit": 100})}
        accumulated_state = dict(init_state)
        seen_stage_msgs: set[str] = set()
        for chunk in graph.graph.stream(init_state, stream_mode="updates", **stream_args):
            for node_name, node_output in chunk.items():
                stage_msg = stage_names.get(node_name, f"执行阶段: {node_name}")
                if stage_msg not in seen_stage_msgs:
                    seen_stage_msgs.add(stage_msg)
                    progress_queue.put({
                        "type": "agent_start",
                        "ticker": ticker,
                        "agent": stage_msg,
                    })
                # 娣卞悎骞讹細瀵逛簬宓屽瀛楀吀锛堝 investment_debate_state锛夐€掑綊鍚堝苟
                if isinstance(node_output, dict):
                    _deep_merge(accumulated_state, node_output)

        final_state = accumulated_state
        signal = graph.process_signal(final_state.get("final_trade_decision", "hold"))

        # Serialize the final state for the API response.
        serialized_state = _serialize_state(
            final_state,
            provider=config_dict.get("llm_provider"),
            model_name=config_dict.get("deep_think_llm"),
        )

        progress_queue.put({"type": "analysis_complete", "ticker": ticker, "signal": signal})

        result = {
            "final_state": serialized_state,
            "signal": signal,
            "ticker": ticker,
            "trade_date": trade_date,
            "model_name": config_dict.get("deep_think_llm"),
        }

        progress_queue.put({"type": "done", "result": result})

    except Exception as e:
        import traceback
        progress_queue.put({"type": "error", "ticker": ticker, "error": str(e), "traceback": traceback.format_exc()})


def _serialize_state(final_state: dict, provider: str | None = None, model_name: str | None = None) -> dict:
    """灏?AgentState 搴忓垪鍖栦负 JSON 鍏煎瀛楀吀"""
    if not final_state:
        return {}

    # 濡傛灉鏄?AgentState 瀵硅薄锛岃浆涓?dict
    state_dict = dict(final_state) if hasattr(final_state, 'items') else {}

    serialized = {}
    for key, value in state_dict.items():
        if key == "messages":
            # LangChain BaseMessage 杞瓧绗︿覆鎽樿锛堜繚鐣欏畬鏁村唴瀹癸級
            msgs = []
            for m in (value or []):
                try:
                    msgs.append({
                        "type": getattr(m, "type", "unknown"),
                        "content": str(getattr(m, "content", ""))[:5000],
                        "name": getattr(m, "name", None),
                    })
                except Exception:
                    msgs.append({"type": "unknown", "content": str(m)[:2000]})
            serialized[key] = msgs
        elif isinstance(value, dict):
            # InvestDebateState / RiskDebateState 绛夊祵濂楀瓧鍏?            # 閫掑綊澶勭悊锛屾妸闈炲簭鍒楀寲鐨勫€艰浆鎴愬瓧绗︿覆
            serialized[key] = _make_json_safe(value)
        elif isinstance(value, str):
            if key.endswith("_report") or key in {"final_trade_decision", "trader_investment_plan", "debate_summary", "risk_report"}:
                serialized[key] = prepend_model_header(value, model_name)
            else:
                serialized[key] = value
        elif isinstance(value, (int, float, bool)):
            serialized[key] = value
        elif value is None:
            serialized[key] = None
        elif isinstance(value, list):
            serialized[key] = _make_json_safe(value)
        else:
            serialized[key] = str(value)[:5000]

    return serialized


def _make_json_safe(obj, depth=0):
    """閫掑綊纭繚瀵硅薄鍙互 JSON 搴忓垪鍖?"""
    if depth > 5:
        return str(obj)[:2000]
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _make_json_safe(v, depth+1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_json_safe(item, depth+1) for item in obj]
    return str(obj)[:2000]


class AnalysisService:
    """鍗曡偂绁ㄥ垎鏋愭湇鍔?"""

    _local_data_cache_lock = threading.Lock()
    _local_data_cache = {
        "expires_at": 0.0,
        "dir_signature": None,
        "data": [],
    }

    def __init__(self, task_manager: TaskManager):
        self.task_manager = task_manager

    async def run_single_stock(
        self,
        task_id: str,
        ticker: str,
        trade_date: str,
        config: AnalysisConfig,
        start_date: str = None,
        end_date: str = None,
        save: bool = True,
    ) -> dict:
        """
        杩愯鍗曡偂绁ㄥ垎鏋?        1. 鍒涘缓瀛愯繘绋?        2. 杞杩涘害闃熷垪
        3. 鏀堕泦缁撴灉

        start_date / end_date: 鐢ㄦ埛閫夋嫨鐨勮捣姝㈡棩鏈燂紝鐢ㄤ簬绛涢€夋湰鍦?CSV 鏁版嵁鑼冨洿
        trade_date: 鍒嗘瀽鐩爣鏃ユ湡锛堝彇 end_date 鎴栫敤鎴锋寚瀹氾級
        """
        config_dict = config.to_dict()
        selected_analysts = config.selected_analysts

        # Determine the data source. Prefer the configured CSV path, otherwise auto-detect one.
        csv_path = config_dict.get("local_csv_path") or self._find_local_csv(ticker)
        if csv_path:
            config_dict["use_local_data"] = True
            config_dict["local_csv_path"] = csv_path
            config_dict["online_tools"] = False
            # 濡傛灉鐢ㄦ埛閫変簡璧锋鏃ユ湡锛岀敤閫夊畾鐨?CSV 瀛愰泦
            if start_date and end_date:
                config_dict["local_csv_path"] = self._filter_csv_by_date(
                    csv_path, start_date, end_date, task_id, ticker
                )
        else:
            config_dict["use_local_data"] = False
            config_dict["online_tools"] = True

        progress_queue = self.task_manager.create_progress_queue(task_id)
        cancel_event = self.task_manager.get_cancel_flag(task_id)
        depth = config_dict.get("max_debate_rounds", 1)

        # Create the subprocess that runs the single-stock analysis.
        process = multiprocessing.Process(
            target=_run_analysis_subprocess,
            args=(ticker, trade_date, config_dict, selected_analysts,
                   progress_queue, cancel_event, depth),
            daemon=True,
        )
        self.task_manager.register_process(task_id, process)
        process.start()

        # 杞杩涘害闃熷垪
        result = None
        loop = asyncio.get_event_loop()

        try:
            while True:
                # Check for cancellation.
                if self.task_manager.is_cancelled(task_id):
                    process.terminate()
                    raise RuntimeError("任务已取消")

                # Non-blocking queue read.
                try:
                    event = await loop.run_in_executor(None, progress_queue.get, True, 1.0)
                except Exception:
                    if not process.is_alive():
                        break
                    continue

                # 鍒嗗彂杩涘害浜嬩欢
                await self.task_manager.emit_progress(task_id, event)

                if event["type"] == "done":
                    result = event["result"]
                    break
                elif event["type"] == "error":
                    raise RuntimeError(f"分析失败: {event['error']}")

                # 鏇存柊杩涘害
                if "ticker" in event:
                    self.task_manager.update_progress(task_id, {
                        "current_ticker": event["ticker"],
                        "status": event["type"],
                    })

        finally:
            # Wait for the subprocess to exit.
            if process.is_alive():
                process.join(timeout=10)
                if process.is_alive():
                    process.kill()

        # 鎶婃棩鏈熻寖鍥村啓鍏ョ粨鏋滐紙鍓嶇灞曠ず鐢級
        if result:
            result["start_date"] = start_date or ""
            result["end_date"] = end_date or trade_date

        # 淇濆瓨缁撴灉
        if result and save:
            self._save_result(task_id, result)

        return result or {}

    def _save_result(self, task_id: str, result: dict):
        """淇濆瓨鍒嗘瀽缁撴灉鍒版暟鎹簱"""
        result_record = ResultRecord(
            result_id=None,
            task_id=task_id,
            ticker=result.get("ticker"),
            result_type="single_stock",
            data=json.dumps(result, ensure_ascii=False, default=str),
        )
        self.task_manager.result_store.save(result_record)

    @staticmethod
    def _filter_csv_by_date(csv_path: str, start_date: str, end_date: str, task_id: str, ticker: str) -> str:
        """鎸夎捣姝㈡棩鏈熺瓫閫?CSV锛岀敓鎴愪复鏃舵枃浠惰繑鍥炶矾寰?"""
        import pandas as pd
        df = pd.read_csv(csv_path)
        date_col = None
        for col in df.columns:
            if col.lower() in ('date', 'datetime', 'timestamp'):
                date_col = col
                break
        if date_col is None:
            return csv_path

        df[date_col] = pd.to_datetime(df[date_col])
        mask = (df[date_col] >= start_date) & (df[date_col] <= end_date)
        filtered = df.loc[mask]

        if filtered.empty:
            return csv_path

        # 鍐欏叆涓存椂鏂囦欢
        import tempfile
        tmp_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "test_data", "_tmp"
        )
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_path = os.path.join(tmp_dir, f"{task_id}_{ticker}.csv")
        filtered.to_csv(tmp_path, index=False)
        return tmp_path

    @staticmethod
    def _find_local_csv(ticker: str) -> Optional[str]:
        """鍦?test_data/ 涓煡鎵惧尮閰嶇殑鏈湴 CSV 鏂囦欢"""
        data_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "test_data"
        )
        if not os.path.isdir(data_dir):
            return None

        ticker_upper = ticker.upper()
        ticker_lower = ticker.lower()
        market_code = None
        code_only = None
        if "." in ticker_lower:
            left, right = ticker_lower.split(".", 1)
            if left.isdigit() and right in ("sh", "sz"):
                code_only = left
                market_code = f"{right}_{left}"

        # Try candidate filenames in priority order.
        candidates = [
            f"{ticker_upper}.csv",
            f"{ticker_lower}.csv",
            f"{ticker}.csv",
        ]
        if market_code:
            candidates.extend([
                f"{market_code}.csv",
                f"{code_only}.csv",
            ])
        # Also scan filenames that contain the ticker.
        for f in os.listdir(data_dir):
            fl = f.lower()
            stem = fl.replace('_sample', '')
            if not fl.endswith('.csv'):
                continue
            if ticker_lower in stem:
                candidates.append(f)
                continue
            if market_code and market_code in stem:
                candidates.append(f)
                continue
            if code_only and code_only in stem:
                candidates.append(f)

        for name in candidates:
            full = os.path.join(data_dir, name)
            if os.path.isfile(full):
                return full
        return None

    @staticmethod
    def get_local_data_info(ticker: str) -> dict:
        """鑾峰彇鏈湴鏁版嵁鐨勫彲鐢ㄦ棩鏈熻寖鍥村拰鏂囦欢淇℃伅"""
        csv_path = AnalysisService._find_local_csv(ticker)
        if not csv_path:
            return {"available": False, "ticker": ticker}

        import pandas as pd
        try:
            df = pd.read_csv(csv_path)
            # 鏌ユ壘鏃ユ湡鍒?            date_col = None
            for col in df.columns:
                if col.lower() in ('date', 'datetime', 'timestamp'):
                    date_col = col
                    break
            if date_col is None:
                return {"available": False, "ticker": ticker, "error": "鎵句笉鍒版棩鏈熷垪"}

            dates = pd.to_datetime(df[date_col]).sort_values()
            available_dates = dates.dt.strftime('%Y-%m-%d').tolist()

            return {
                "available": True,
                "ticker": ticker,
                "file": os.path.basename(csv_path),
                "file_path": csv_path,
                "total_rows": len(df),
                "date_range": {
                    "start": available_dates[0],
                    "end": available_dates[-1],
                },
                "available_dates": available_dates,
            }
        except Exception as e:
            return {"available": False, "ticker": ticker, "error": str(e)}

    @staticmethod
    def _detect_market_type(filename: str) -> tuple[str, str, str]:
        """浠庢枃浠跺悕鍒ゆ柇甯傚満绫诲瀷骞舵彁鍙?ticker 鍜屾樉绀哄悕銆?        A鑲? 涓枃鍚峗sh/sz_浠ｇ爜.csv -> market='a_stock', ticker='浠ｇ爜.market', name='涓枃鍚?
        缇庤偂: TICKER.csv -> market='us_stock', ticker='TICKER', name='TICKER'
        """
        import re
        base = os.path.splitext(filename)[0].replace('_sample', '')
        m = re.match(r'^(.+)_(sh|sz)_(\d{6})$', base, re.IGNORECASE)
        if m:
            cn_name = m.group(1)
            market_code = m.group(2).lower()
            stock_code = m.group(3)
            return 'a_stock', f"{stock_code}.{market_code}", cn_name
        return 'us_stock', base.upper(), base.upper()

    @staticmethod
    def _normalize_date_text(value: str) -> Optional[str]:
        """Normalize common CSV date values to YYYY-MM-DD when possible."""
        if value is None:
            return None

        text = str(value).strip()
        if not text:
            return None

        if len(text) >= 10 and text[4] in "-/" and text[7] in "-/":
            return text[:10].replace("/", "-")

        for fmt in ("%Y%m%d", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
            try:
                return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
            except ValueError:
                continue

        return None

    @staticmethod
    def _scan_csv_summary(filepath: str) -> Optional[dict]:
        """Read minimal CSV metadata without loading the full file into pandas."""
        try:
            with open(filepath, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames:
                    return None

                date_col = next(
                    (col for col in reader.fieldnames if col and col.lower() in ("date", "datetime", "timestamp")),
                    None,
                )
                if date_col is None:
                    return None

                total_rows = 0
                first_date = None
                last_date = None

                for row in reader:
                    total_rows += 1
                    normalized = AnalysisService._normalize_date_text(row.get(date_col))
                    if normalized:
                        if first_date is None:
                            first_date = normalized
                        last_date = normalized

                if total_rows == 0 or first_date is None or last_date is None:
                    return None

                return {
                    "total_rows": total_rows,
                    "date_range": {
                        "start": first_date,
                        "end": last_date,
                    },
                }
        except Exception:
            return None

    @staticmethod
    def list_available_local_data() -> list[dict]:
        """鍒楀嚭 test_data/ 涓墍鏈夊彲鐢ㄧ殑鏈湴鏁版嵁鏂囦欢銆?"""
        data_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "test_data"
        )
        if not os.path.isdir(data_dir):
            return []

        entries = []
        with os.scandir(data_dir) as it:
            for entry in it:
                if entry.is_file() and entry.name.lower().endswith(".csv"):
                    stat = entry.stat()
                    entries.append((entry.name, stat.st_mtime_ns, stat.st_size))

        entries.sort(key=lambda item: item[0].lower())
        dir_signature = tuple(entries)

        with AnalysisService._local_data_cache_lock:
            cache = AnalysisService._local_data_cache
            if cache["dir_signature"] == dir_signature and cache["expires_at"] > time.time():
                return list(cache["data"])

        results = []
        for filename, _, _ in entries:
            filepath = os.path.join(data_dir, filename)
            meta = AnalysisService._scan_csv_summary(filepath)
            if not meta:
                continue

            market_type, ticker, display_name = AnalysisService._detect_market_type(filename)
            results.append({
                "ticker": ticker,
                "market_type": market_type,
                "name": display_name,
                "file": filename,
                "total_rows": meta["total_rows"],
                "date_range": meta["date_range"],
            })

        with AnalysisService._local_data_cache_lock:
            AnalysisService._local_data_cache = {
                "expires_at": time.time() + 30.0,
                "dir_signature": dir_signature,
                "data": list(results),
            }

        return results




