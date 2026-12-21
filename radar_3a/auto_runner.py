"""
路線 3A 全自動無人值守每日例行排程引擎（Daily Mark-to-Market + 每月 15 號自動 T+1 真實開盤價換股）

設計原則（100% 忠實還原零灌水回測，絕不每日亂換股多繳稅！）：
1. 每個交易日（每週一～五 15:30，若電腦關機錯過則開機自動補跑）：
   - 【步驟 A】若昨日盤後有預約換股單（pending_orders.json），嚴格抓取「下一個真實交易日 (T+1) 的開盤價」自動模擬成交：
     * 買進若遇開盤漲停鎖死 (>= +9.5%) 或停牌零量 → 自動跳過改買備補名單 (#11~#15)！
     * 賣出若遇一字跌停鎖死 (<= -9.5% 且 H==L) 或停牌零量 → 自動保留至開鎖日再賣！
     * 若逢每年 1 月首次換股 → 先自動將 0050 與 F2c 調回 50% / 50% 再平衡！
   - 【步驟 B】自動補齊自上次紀錄以來「每一個遺漏交易日」的逐日盯市淨值 (nav_history.csv) 與自動除息入帳，
     就算電腦關機出國一週，一開機曲線也會自動補得平順無斷層！
   - 【步驟 C】若今日已達「每月 15 日後」且本月份最新 MOPS 月營收尚未換股：
     * 自動掃描全市場 1,995 檔產出本月目標名單、存檔戰報，並寫入「明日開盤預約單 (pending_orders.json)」，
       明天收盤後自動以明天真實開盤價結算成交（杜絕同日收盤價偷看未來）！
"""

from __future__ import annotations

import datetime as dt
import json
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    DATA_DIR,
    DEFAULT_CFG,
    NAV_HISTORY_FILE,
    STATE_FILE,
    TRADE_LOG_FILE,
    Strategy3AConfig,
)
from .data_fetcher import fetch_yf_ohlcv_batch
from .paper_ledger import (
    _compute_nav_dict,
    _credit_pending_dividends,
    append_trade_logs,
    calc_buy_order,
    calc_sell_order,
    init_paper_portfolio,
    load_state,
    save_scan_report_md,
    save_state,
    upsert_nav_history,
)
from .strategy_3a import ScanResult, diff_actions, run_live_scan

PENDING_ORDERS_FILE = DATA_DIR / "pending_orders.json"
AUTO_STATUS_FILE = DATA_DIR / "auto_status.json"
AUTO_LOG_FILE = DATA_DIR / "auto_runner.log"
LAST_SCAN_CACHE = DATA_DIR / "last_scan_cache.json"


def _append_log(msg: str, log_file: Path = AUTO_LOG_FILE) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_pending_orders(path: Path = PENDING_ORDERS_FILE) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_pending_orders(data: dict[str, Any] | None, path: Path = PENDING_ORDERS_FILE) -> None:
    if data is None:
        if path.exists():
            path.unlink()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_auto_status(path: Path = AUTO_STATUS_FILE) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_auto_status(status: dict[str, Any], path: Path = AUTO_STATUS_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")


def _find_bar_on_or_after(df: pd.DataFrame | None, target_date: pd.Timestamp) -> tuple[pd.Series | None, float | None]:
    """回傳指定日期當天的 K 棒與前一日收盤價（嚴格不看未來）。"""
    if df is None or df.empty:
        return None, None
    dates = pd.to_datetime(df["date"])
    idx_arr = np.where(dates == target_date)[0]
    if len(idx_arr) == 0:
        return None, None
    i = int(idx_arr[0])
    prev_c = float(df["close"].iloc[i - 1]) if i > 0 and np.isfinite(df["close"].iloc[i - 1]) else None
    return df.iloc[i], prev_c


def execute_pending_orders_at_next_open(
    state: dict[str, Any],
    pending: dict[str, Any],
    ohlcv_map: dict[str, pd.DataFrame],
    exec_date_ts: pd.Timestamp,
    cfg: Strategy3AConfig = DEFAULT_CFG,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[dict[str, Any]], str]:
    """
    純執行引擎（方便單元測試與實盤共用）：
    於 exec_date_ts（嚴格為 signal_date 的下一個真實交易日）以「真實開盤價」模擬成交：
    - 賣出遇跌停鎖死或零量停牌 → 延至下一個交易日
    - 買進遇開盤漲停 (>= +9.5%) 或停牌或異常跳空 → 自動跳過改買下一順位備補股
    - 若標記 annual_rebalance=True → 先將核心 0050 / 衛星調回 50/50
    """
    st = json.loads(json.dumps(state))
    exec_date_str = exec_date_ts.strftime("%Y-%m-%d")
    slip = float(st.get("slippage_rate", cfg.stock_slippage_rate))
    slots = int(st.get("slots", cfg.default_slots))
    core_tk = st.get("core_ticker", cfg.core_ticker)

    trade_rows: list[dict[str, Any]] = []
    holdings = st["satellite"]["holdings"]

    # 取得核心 0050 於 exec_date 之開盤價與收盤價
    core_bar, _ = _find_bar_on_or_after(ohlcv_map.get(core_tk), exec_date_ts)
    if core_bar is None or not np.isfinite(core_bar["open"]) or float(core_bar["open"]) <= 0:
        return st, pending, [], f"{exec_date_str} 尚無 {core_tk} 開盤報價，保留預約單待下次執行。"
    core_open = round(float(core_bar["open"]), 2)
    core_close = round(float(core_bar["close"]), 2)
    st["core"]["last_price"] = core_close
    st["benchmark_0050"]["last_price"] = core_close

    # 1. 先賣出預約清單中淘汰之持股（檢查一字跌停鎖死與停牌）
    remaining_sells: list[dict[str, Any]] = []
    for item in pending.get("sell_list", []):
        sid = str(item["stock_id"])
        if sid not in holdings:
            continue
        h = holdings[sid]
        tk = h.get("yf_ticker") or item.get("yf_ticker")
        bar, prev_c = _find_bar_on_or_after(ohlcv_map.get(tk), exec_date_ts)
        if bar is None:
            remaining_sells.append(item)
            continue
        op, hi, lo, vol = float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["volume"])
        is_zero = (not np.isfinite(op)) or op <= 0 or (not np.isfinite(vol)) or vol <= 0
        is_ld_lock = (
            prev_c is not None and prev_c > 0 and op <= prev_c * 0.905 and abs(hi - lo) <= 1e-6
        )
        if is_zero or is_ld_lock:
            remaining_sells.append(item)
            continue

        sh = int(h["shares"])
        ep, gross, fee_tax, net_in = calc_sell_order(
            sh, op, cfg.stock_fee_rate, cfg.stock_tax_rate, slip, cfg.min_fee_ntd
        )
        cost_total = float(h.get("entry_cost_total", sh * float(h.get("entry_price", op))))
        pnl = round(net_in - cost_total, 2)
        st["satellite"]["cash"] = round(st["satellite"]["cash"] + net_in, 2)
        del holdings[sid]
        trade_rows.append(
            {
                "date": exec_date_str,
                "account": "SAT_F2C",
                "action": "SELL",
                "stock_id": sid,
                "name": h.get("name", sid),
                "shares": sh,
                "market_price": round(op, 2),
                "exec_price": ep,
                "gross_ntd": gross,
                "fee_tax_ntd": fee_tax,
                "net_cash_delta": net_in,
                "realized_pnl": pnl,
                "note": f"自動月換股開盤賣出（信號日 {pending['signal_date']}）",
            }
        )

    # 2. 若需年度 50/50 再平衡（每年 1 月首次換股），於開盤價調整核心與衛星總資金比例
    if pending.get("annual_rebalance"):
        # 以今日開盤價估計核心與衛星淨值
        core_nav_op = int(st["core"]["shares"]) * core_open + float(st["core"]["cash"])
        sat_eq_op = 0.0
        for sid, h in holdings.items():
            b_h, _ = _find_bar_on_or_after(ohlcv_map.get(h.get("yf_ticker")), exec_date_ts)
            px_h = float(b_h["open"]) if (b_h is not None and np.isfinite(b_h["open"]) and float(b_h["open"]) > 0) else float(h["last_price"])
            sat_eq_op += int(h["shares"]) * px_h
        sat_nav_op = sat_eq_op + float(st["satellite"]["cash"])
        tot_op = core_nav_op + sat_nav_op
        diff = tot_op * cfg.core_weight - core_nav_op

        if abs(diff) >= tot_op * 0.01:
            if diff < 0:
                sell_sh = min(int(st["core"]["shares"]), int((-diff) // core_open))
                if sell_sh > 0:
                    ep, gross, fee_tax, net_in = calc_sell_order(
                        sell_sh, core_open, cfg.etf_fee_rate, cfg.etf_tax_rate, 0.0, cfg.min_fee_ntd
                    )
                    avg_c = float(st["core"].get("avg_cost", core_open))
                    st["core"]["shares"] = int(st["core"]["shares"]) - sell_sh
                    st["satellite"]["cash"] = round(st["satellite"]["cash"] + net_in, 2)
                    trade_rows.append(
                        {
                            "date": exec_date_str,
                            "account": "CORE_0050",
                            "action": "ANNUAL_REBAL_SELL",
                            "stock_id": "0050",
                            "name": "元大台灣50",
                            "shares": sell_sh,
                            "market_price": core_open,
                            "exec_price": ep,
                            "gross_ntd": gross,
                            "fee_tax_ntd": fee_tax,
                            "net_cash_delta": net_in,
                            "realized_pnl": round(net_in - sell_sh * avg_c, 2),
                            "note": "自動年度再平衡：賣超額 0050 撥入衛星",
                        }
                    )
            else:
                # 先用衛星現金撥回買 0050（若不夠則小幅等比減碼續留持股）
                raised = 0.0
                use_cash = min(float(st["satellite"]["cash"]), diff)
                if use_cash > 0:
                    st["satellite"]["cash"] = round(st["satellite"]["cash"] - use_cash, 2)
                    raised += use_cash
                still = diff - raised
                if still > 1000.0 and sat_eq_op > 0:
                    trim_ratio = min(0.9, still / sat_eq_op)
                    for sid, h in list(holdings.items()):
                        b_h, _ = _find_bar_on_or_after(ohlcv_map.get(h.get("yf_ticker")), exec_date_ts)
                        if b_h is None or not np.isfinite(b_h["open"]) or float(b_h["open"]) <= 0:
                            continue
                        op_h = float(b_h["open"])
                        sh_all = int(h["shares"])
                        sell_sh = int(round(sh_all * trim_ratio))
                        if sell_sh <= 0:
                            continue
                        ep, gross, fee_tax, net_in = calc_sell_order(
                            sell_sh, op_h, cfg.stock_fee_rate, cfg.stock_tax_rate, slip, cfg.min_fee_ntd
                        )
                        u_cost = float(h.get("entry_cost_total", sh_all * float(h["entry_price"]))) / max(sh_all, 1)
                        h["shares"] = sh_all - sell_sh
                        h["entry_cost_total"] = round(max(0.0, float(h.get("entry_cost_total", 0.0)) - sell_sh * u_cost), 2)
                        if h["shares"] <= 0:
                            del holdings[sid]
                        raised += net_in
                        trade_rows.append(
                            {
                                "date": exec_date_str,
                                "account": "SAT_F2C",
                                "action": "ANNUAL_REBAL_TRIM",
                                "stock_id": sid,
                                "name": h.get("name", sid),
                                "shares": sell_sh,
                                "market_price": round(op_h, 2),
                                "exec_price": ep,
                                "gross_ntd": gross,
                                "fee_tax_ntd": fee_tax,
                                "net_cash_delta": net_in,
                                "realized_pnl": round(net_in - sell_sh * u_cost, 2),
                                "note": "自動年度再平衡：等比減碼撥回 0050",
                            }
                        )
                buy_bud = raised + float(st["core"]["cash"])
                b_sh, b_ep, b_gross, b_fee, b_out = calc_buy_order(
                    buy_bud, core_open, cfg.etf_fee_rate, 0.0, cfg.min_fee_ntd
                )
                st["core"]["cash"] = round(buy_bud - b_out, 2)
                if b_sh > 0:
                    old_sh = int(st["core"]["shares"])
                    old_cost = old_sh * float(st["core"].get("avg_cost", core_open))
                    new_sh = old_sh + b_sh
                    st["core"]["shares"] = new_sh
                    st["core"]["avg_cost"] = round((old_cost + b_out) / max(new_sh, 1), 4)
                    st["core"]["cost_total"] = round(float(st["core"].get("cost_total", old_cost)) + b_out, 2)
                    trade_rows.append(
                        {
                            "date": exec_date_str,
                            "account": "CORE_0050",
                            "action": "ANNUAL_REBAL_BUY",
                            "stock_id": "0050",
                            "name": "元大台灣50",
                            "shares": b_sh,
                            "market_price": core_open,
                            "exec_price": b_ep,
                            "gross_ntd": b_gross,
                            "fee_tax_ntd": b_fee,
                            "net_cash_delta": -b_out,
                            "realized_pnl": 0.0,
                            "note": "自動年度再平衡：加碼 0050 恢復 50%",
                        }
                    )
        st["last_annual_rebalance_year"] = int(exec_date_ts.year)

    # 3. 以衛星現金均分買進新入選股（自動跳過開盤漲停鎖死／停牌／異常跳空，依序遞補備補股！）
    need = max(0, slots - len(holdings))
    skipped_log: list[str] = []
    buyable: list[tuple[dict[str, Any], float, float]] = []  # (item, open_px, close_px)

    if need > 0 and float(st["satellite"]["cash"]) > 5000.0:
        for item in pending.get("buy_candidates", []):
            if len(buyable) >= need:
                break
            sid = str(item["stock_id"])
            if sid in holdings:
                continue
            tk = item.get("yf_ticker")
            bar, prev_c = _find_bar_on_or_after(ohlcv_map.get(tk), exec_date_ts)
            if bar is None:
                continue
            op, cl, vol = float(bar["open"]), float(bar["close"]), float(bar["volume"])
            if not (np.isfinite(op) and op > 0 and np.isfinite(vol) and vol > 0):
                skipped_log.append(f"{sid}(停牌)")
                continue
            if prev_c is not None and prev_c > 0:
                oret = op / prev_c - 1.0
                if oret >= 0.095:
                    skipped_log.append(f"{sid}(開盤漲停)")
                    continue
                if abs(oret) > 0.105:
                    skipped_log.append(f"{sid}(異常跳空)")
                    continue
            buyable.append((item, op, cl))

        for idx, (item, op, cl) in enumerate(buyable):
            rem = len(buyable) - idx
            alloc = float(st["satellite"]["cash"]) / rem
            sid = str(item["stock_id"])
            sh, ep, gross, fee, out = calc_buy_order(
                alloc, op, cfg.stock_fee_rate, slip, cfg.min_fee_ntd
            )
            if sh <= 0:
                continue
            st["satellite"]["cash"] = round(st["satellite"]["cash"] - out, 2)
            holdings[sid] = {
                "name": item["name"],
                "yf_ticker": item["yf_ticker"],
                "shares": sh,
                "entry_price": ep,
                "entry_cost_total": out,
                "entry_date": exec_date_str,
                "last_price": round(cl, 2),
            }
            trade_rows.append(
                {
                    "date": exec_date_str,
                    "account": "SAT_F2C",
                    "action": "BUY",
                    "stock_id": sid,
                    "name": item["name"],
                    "shares": sh,
                    "market_price": round(op, 2),
                    "exec_price": ep,
                    "gross_ntd": gross,
                    "fee_tax_ntd": fee,
                    "net_cash_delta": -out,
                    "realized_pnl": 0.0,
                    "note": f"自動月換股開盤買進 (#{item.get('rank','?')} 信號日 {pending['signal_date']})",
                }
            )

    st["last_rebalance_ym"] = pending["rev_ym"]

    # 若仍有跌停鎖死賣不掉的持股，留待下一個交易日續賣；否則清空預約單
    next_pending: dict[str, Any] | None = None
    if remaining_sells:
        next_pending = {
            "signal_date": exec_date_str,
            "rev_ym": pending["rev_ym"],
            "annual_rebalance": False,
            "sell_list": remaining_sells,
            "buy_candidates": [c for c in pending.get("buy_candidates", []) if str(c["stock_id"]) not in holdings],
            "note": f"前日有 {len(remaining_sells)} 檔跌停/停牌未能賣出，順延至次日開盤續執行",
        }

    summary = f"已於 {exec_date_str} 真實開盤價執行自動換股：共 {len(trade_rows)} 筆成交"
    if skipped_log:
        summary += f"（自動跳過改遞補：{', '.join(skipped_log)}）"
    if remaining_sells:
        summary += f"（{len(remaining_sells)} 檔跌停鎖死延至明日）"
    return st, next_pending, trade_rows, summary


def catchup_mark_to_market_history(
    state: dict[str, Any],
    ohlcv_map: dict[str, pd.DataFrame],
    nav_path: Path = NAV_HISTORY_FILE,
    log_path: Path = TRADE_LOG_FILE,
) -> tuple[dict[str, Any], dict[str, Any], int]:
    """
    補齊自上次 nav_history 最後日期以來的所有交易日逐日盯市淨值（含自動除息入帳），
    確保就算電腦關機多日，開機後淨值曲線依然逐日完整無斷層！
    """
    st = json.loads(json.dumps(state))
    core_tk = st.get("core_ticker", DEFAULT_CFG.core_ticker)
    core_df = ohlcv_map.get(core_tk)
    if core_df is None or core_df.empty:
        return st, _compute_nav_dict(st, st["start_date"]), 0

    core_df = core_df.sort_values("date").reset_index(drop=True)
    last_recorded = st["start_date"]
    if nav_path.exists():
        df_nav = pd.read_csv(nav_path, dtype={"date": str})
        if not df_nav.empty:
            last_recorded = str(df_nav["date"].max())

    # 篩選出 >= last_recorded 且 >= start_date 的交易日（含今日重算更新）
    start_ts = pd.Timestamp(st["start_date"])
    last_rec_ts = pd.Timestamp(last_recorded)
    target_dates = [
        pd.Timestamp(d)
        for d in core_df["date"]
        if pd.Timestamp(d) >= start_ts and pd.Timestamp(d) >= last_rec_ts
    ]
    if not target_dates:
        target_dates = [pd.Timestamp(core_df["date"].iloc[-1])]

    # 預先索引收盤價 Series（向前補值僅供停牌日估值）
    close_series: dict[str, pd.Series] = {}
    for tk, df_s in ohlcv_map.items():
        if df_s is not None and not df_s.empty:
            close_series[tk] = df_s.set_index("date")["close"].sort_index()

    div_rows: list[dict[str, Any]] = []
    days_updated = 0
    last_snap = None

    for d_ts in target_dates:
        d_str = d_ts.strftime("%Y-%m-%d")
        # 1. 檢查截至 d_str 是否有新除息入帳
        _credit_pending_dividends(st, div_rows, d_str)

        # 2. 更新核心 0050 與所有衛星持股在 d_ts 的收盤價
        c_ser = close_series.get(core_tk)
        if c_ser is not None:
            sub_c = c_ser[c_ser.index <= d_ts]
            if not sub_c.empty:
                px_c = round(float(sub_c.iloc[-1]), 2)
                st["core"]["last_price"] = px_c
                st["benchmark_0050"]["last_price"] = px_c

        for sid, h in st["satellite"]["holdings"].items():
            tk = h.get("yf_ticker")
            s_ser = close_series.get(tk) if tk else None
            if s_ser is not None:
                sub_s = s_ser[s_ser.index <= d_ts]
                if not sub_s.empty:
                    h["last_price"] = round(float(sub_s.iloc[-1]), 2)

        snap = _compute_nav_dict(st, d_str)
        df_after = upsert_nav_history(snap, nav_path)
        snap["mdd_3a_pct"] = float(df_after.iloc[-1]["mdd_3a_pct"])
        snap["mdd_0050_pct"] = float(df_after.iloc[-1]["mdd_0050_pct"])
        last_snap = snap
        days_updated += 1

    if div_rows:
        append_trade_logs(div_rows, log_path)
    return st, last_snap or _compute_nav_dict(st, last_recorded), days_updated


def run_daily_automation(
    auto_init_if_missing: bool = True,
    default_capital: float = 1_000_000.0,
    default_slots: int = 10,
    cfg: Strategy3AConfig = DEFAULT_CFG,
    state_path: Path = STATE_FILE,
    log_path: Path = TRADE_LOG_FILE,
    nav_path: Path = NAV_HISTORY_FILE,
    pending_path: Path = PENDING_ORDERS_FILE,
    status_path: Path = AUTO_STATUS_FILE,
) -> dict[str, Any]:
    """每日排程主入口（可由 Windows 工作排程器每日自動呼叫，或在儀表板一鍵手動觸發）。"""
    now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    events: list[str] = []

    try:
        state = load_state(state_path)
        if state is None:
            if not auto_init_if_missing:
                raise RuntimeError("尚未初始化模擬盤。")
            _append_log("偵測到尚未建立模擬盤，自動以預設 100 萬 / 10 檔初始化 3A 模擬盤...")
            scan = run_live_scan(slots=default_slots, cfg=cfg)
            state, init_rows = init_paper_portfolio(
                scan=scan,
                initial_capital=default_capital,
                slots=default_slots,
                cfg=cfg,
                state_path=state_path,
                log_path=log_path,
                nav_path=nav_path,
            )
            save_scan_report_md(scan, state)
            events.append(f"自動初始化模擬盤完成（{len(init_rows)} 筆建倉）")

        core_tk = state.get("core_ticker", cfg.core_ticker)
        pending = load_pending_orders(pending_path)

        # 收集本次需要抓行情的標的（0050 + 現有持股 + 預約買賣標的）
        tickers = {core_tk}
        for h in state["satellite"]["holdings"].values():
            if h.get("yf_ticker"):
                tickers.add(h["yf_ticker"])
        if pending:
            for item in pending.get("sell_list", []) + pending.get("buy_candidates", []):
                if item.get("yf_ticker"):
                    tickers.add(item["yf_ticker"])

        # 抓近 35 日日線（足以涵蓋連續長假與電腦多日關機補跑！）
        ohlcv_map = fetch_yf_ohlcv_batch(sorted(tickers), lookback_cal_days=35)
        core_df = ohlcv_map.get(core_tk)
        if core_df is None or core_df.empty:
            raise RuntimeError(f"無法從 Yahoo Finance 取得 {core_tk} 行情。")

        core_dates = sorted(pd.to_datetime(core_df["date"]).unique())
        latest_mkt_ts = pd.Timestamp(core_dates[-1])
        latest_mkt_str = latest_mkt_ts.strftime("%Y-%m-%d")

        # === STEP A：若有昨日/前期預約單，尋找 signal_date 之後的第一個真實交易日執行開盤換股 ===
        while pending is not None:
            sig_ts = pd.Timestamp(pending["signal_date"])
            next_days = [pd.Timestamp(d) for d in core_dates if pd.Timestamp(d) > sig_ts]
            if not next_days:
                events.append(f"預約換股單（信號日 {pending['signal_date']}）等待次一交易日開盤執行")
                break
            exec_ts = next_days[0]
            # 先補齊到 exec_ts 前一日的淨值與除息，避免先換股才估前日淨值
            state, pending_next, exec_trades, msg = execute_pending_orders_at_next_open(
                state, pending, ohlcv_map, exec_ts, cfg=cfg
            )
            save_state(state, state_path)
            append_trade_logs(exec_trades, log_path)
            save_pending_orders(pending_next, pending_path)
            events.append(msg)
            _append_log(msg)
            pending = pending_next
            if pending is not None and pd.Timestamp(pending["signal_date"]) >= latest_mkt_ts:
                break

        # === STEP B：自動補齊所有遺漏交易日的逐日盯市淨值曲線與除息入帳 ===
        state, snap, n_days = catchup_mark_to_market_history(state, ohlcv_map, nav_path=nav_path, log_path=log_path)
        save_state(state, state_path)
        events.append(
            f"已更新淨值至 {snap['date']}（補算 {n_days} 個交易日｜3A {snap['ret_3a_pct']:+.2f}% vs 0050 {snap['ret_0050_pct']:+.2f}%）"
        )

        # === STEP C：若已達每月 >= 15 日且尚未對最新完整月營收換股 → 自動掃描全市場並掛「明日開盤預約單」===
        if pending is None and latest_mkt_ts.day >= cfg.recommended_rebal_day:
            # 先確認最新應該對應的營收月份（上個月）
            prev_total = latest_mkt_ts.year * 12 + (latest_mkt_ts.month - 1) - 1
            exp_ym = f"{prev_total // 12}-{prev_total % 12 + 1:02d}"
            if state.get("last_rebalance_ym") != exp_ym:
                _append_log(f"到達本月換股窗口（{latest_mkt_str}，目標營收月 {exp_ym}），開始自動掃描全市場 1,995 檔...")
                held_ids = list(state["satellite"]["holdings"].keys())
                scan = run_live_scan(slots=int(state["slots"]), held_stock_ids=held_ids, cfg=cfg)
                got_ym = f"{scan.rev_ym[0]}-{scan.rev_ym[1]:02d}"

                # 同步寫入儀表板快取與 Markdown 戰報
                from dashboard_server import _save_last_scan
                _save_last_scan(scan)
                save_scan_report_md(scan, state)

                if got_ym == state.get("last_rebalance_ym"):
                    events.append(f"MOPS {exp_ym} 月營收尚未公告滿 1,400 家（目前僅取到 {got_ym}），明日自動重試")
                else:
                    acts = diff_actions(scan, state["satellite"]["holdings"])
                    need_annual = (
                        latest_mkt_ts.month == 1
                        and latest_mkt_ts.year > int(state.get("last_annual_rebalance_year", latest_mkt_ts.year))
                    )
                    if not acts["sell"] and not acts["buy"] and not need_annual:
                        state["last_rebalance_ym"] = got_ym
                        save_state(state, state_path)
                        events.append(f"本月 ({got_ym}) 掃描完成：持股完全不變（省下 100% 費稅）")
                    else:
                        # 保留全部候選股排序（含備補）供隔日開盤遇漲停自動遞補
                        buy_cands = []
                        if not scan.all_passed.empty:
                            for _, r in scan.all_passed.iterrows():
                                buy_cands.append(
                                    {
                                        "rank": int(r["rank"]),
                                        "stock_id": str(r["stock_id"]),
                                        "name": str(r["name"]),
                                        "yf_ticker": str(r["yf_ticker"]),
                                        "close": float(r["close"]),
                                        "yoy_pct": float(r["yoy_pct"]),
                                    }
                                )
                        sell_list = [
                            {
                                "stock_id": str(x["stock_id"]),
                                "name": str(x["name"]),
                                "yf_ticker": state["satellite"]["holdings"][str(x["stock_id"])].get("yf_ticker"),
                            }
                            for x in acts["sell"]
                        ]
                        pending_obj = {
                            "signal_date": latest_mkt_str,
                            "rev_ym": got_ym,
                            "annual_rebalance": need_annual,
                            "sell_list": sell_list,
                            "buy_candidates": buy_cands[: int(state["slots"]) + 10],
                            "planned_buy_preview": [
                                {"stock_id": str(x["stock_id"]), "name": str(x["name"])} for x in acts["buy"]
                            ],
                            "keep_preview": [
                                {"stock_id": str(x["stock_id"]), "name": str(x["name"])} for x in acts["keep"]
                            ],
                            "note": "將於下一個交易日自動以真實開盤價結算模擬成交",
                        }
                        save_pending_orders(pending_obj, pending_path)
                        msg_q = (
                            f"已產生本月 ({got_ym}) 換股預約單：預計賣出 {len(sell_list)} 檔、"
                            f"新買 {len(acts['buy'])} 檔、續抱 {len(acts['keep'])} 檔"
                            + ("（含年度 50/50 再平衡）" if need_annual else "")
                            + " → 將於明日真實開盤價自動成交！"
                        )
                        events.append(msg_q)
                        _append_log(msg_q)

        # 計算下次換股月份提示
        cur_ym = state.get("last_rebalance_ym", "")
        next_hint = "每月 15 日後第一個交易日盤後掃描 → 隔日開盤自動成交"
        if cur_ym and len(cur_ym) == 7:
            cy, cm = int(cur_ym[:4]), int(cur_ym[5:7])
            # cur_ym 是營收月份（例如 2026-11 代表已在 2026-12 換過，下次為 2027-01-15）
            nxt_total = cy * 12 + (cm - 1) + 2
            next_hint = f"{nxt_total // 12}-{nxt_total % 12 + 1:02d}-15 盤後自動掃描 → 次日開盤自動換股"

        status_obj = {
            "last_run_time": now_str,
            "ok": True,
            "market_date": latest_mkt_str,
            "last_rebalance_ym": state.get("last_rebalance_ym"),
            "next_rebalance_hint": next_hint,
            "summary": "；".join(events),
            "events": events,
            "error": None,
        }
        _save_auto_status(status_obj, status_path)
        _append_log(f"每日例行完成：{status_obj['summary']}")
        return status_obj

    except Exception as e:
        err_msg = f"{type(e).__name__}: {e}"
        _append_log(f"[ERROR] {err_msg}\n{traceback.format_exc()}")
        status_obj = {
            "last_run_time": now_str,
            "ok": False,
            "market_date": None,
            "summary": f"執行發生異常：{err_msg}",
            "events": events,
            "error": err_msg,
        }
        _save_auto_status(status_obj, status_path)
        return status_obj
