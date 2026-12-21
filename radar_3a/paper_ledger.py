"""
路線 3A 模擬盤自動記帳本（Paper Trading Ledger）：
- 狀態檔：data/portfolio_state.json（核心 0050 + 衛星 F2c + 同日同本金虛擬 100% 0050 對照組）
- 交易日誌：data/trade_log.csv（永久追加記錄每一筆買進、賣出、再平衡、除息入帳）
- 淨值紀錄：data/nav_history.csv（記錄 3A vs 100% 0050 累積報酬、超額報酬與最大回撤）

嚴格防灌水設計：
1. 預設套用與回測相同的嚴苛摩擦（買賣手續費 0.1425% 低消 20 元 + 賣出證交稅 0.3% / ETF 0.1% + 單邊滑價 0.15%）。
2. 續留持股完全不動（省下無謂 0.3% 證交稅），僅賣出淘汰股、買進新入選股。
3. 自動追蹤除息日現金股息（冪等防重複入帳），確保 0050 與個股配息都公平計入總報酬！
4. 支援 `--skip`（遇開盤漲停鎖死時自動用備補 #11~#15 遞補）與 `--override-price`（填入真實券商開盤價）。
"""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    DATA_DIR,
    DEFAULT_CFG,
    NAV_HISTORY_FILE,
    REPORTS_DIR,
    STATE_FILE,
    TRADE_LOG_FILE,
    Strategy3AConfig,
    ensure_ascii_ca_bundle,
)
from .data_fetcher import fetch_yf_ohlcv_batch
from .strategy_3a import ScanResult, diff_actions

ensure_ascii_ca_bundle()

import yfinance as yf

TRADE_LOG_COLUMNS = [
    "date",
    "account",
    "action",
    "stock_id",
    "name",
    "shares",
    "market_price",
    "exec_price",
    "gross_ntd",
    "fee_tax_ntd",
    "net_cash_delta",
    "realized_pnl",
    "note",
]

NAV_COLUMNS = [
    "date",
    "total_nav",
    "core_nav",
    "sat_nav",
    "core_weight_pct",
    "ret_3a_pct",
    "bm_0050_nav",
    "ret_0050_pct",
    "excess_pct",
    "mdd_3a_pct",
    "mdd_0050_pct",
]


def calc_buy_order(
    budget_ntd: float,
    market_price: float,
    fee_rate: float,
    slippage_rate: float,
    min_fee: float,
) -> tuple[int, float, float, float, float]:
    """
    計算可買進整數股數（支援台灣盤中零股）與真實扣款。
    回傳：(shares, exec_price, gross_ntd, fee_ntd, total_outflow)
    """
    if budget_ntd <= min_fee or market_price <= 0:
        return 0, 0.0, 0.0, 0.0, 0.0
    exec_price = round(market_price * (1.0 + slippage_rate), 4)
    # 先估最大可買股數，再微調確保 gross + max(gross*fee_rate, min_fee) <= budget_ntd
    est_shares = int((budget_ntd - min_fee) // (exec_price * (1.0 + fee_rate)))
    if est_shares <= 0:
        est_shares = int((budget_ntd - min_fee) // exec_price)
    while est_shares > 0:
        gross = est_shares * exec_price
        fee = max(gross * fee_rate, min_fee)
        if gross + fee <= budget_ntd + 1e-6:
            return est_shares, exec_price, round(gross, 2), round(fee, 2), round(gross + fee, 2)
        est_shares -= 1
    return 0, exec_price, 0.0, 0.0, 0.0


def calc_sell_order(
    shares: int,
    market_price: float,
    fee_rate: float,
    tax_rate: float,
    slippage_rate: float,
    min_fee: float,
) -> tuple[float, float, float, float]:
    """回傳：(exec_price, gross_ntd, fee_tax_ntd, net_inflow)"""
    if shares <= 0 or market_price <= 0:
        return 0.0, 0.0, 0.0, 0.0
    exec_price = round(market_price * (1.0 - slippage_rate), 4)
    gross = shares * exec_price
    fee = max(gross * fee_rate, min_fee)
    tax = gross * tax_rate
    fee_tax = fee + tax
    net_inflow = max(0.0, gross - fee_tax)
    return exec_price, round(gross, 2), round(fee_tax, 2), round(net_inflow, 2)


def load_state(state_path: Path = STATE_FILE) -> dict[str, Any] | None:
    if not state_path.exists():
        return None
    return json.loads(state_path.read_text(encoding="utf-8"))


def save_state(state: dict[str, Any], state_path: Path = STATE_FILE) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def append_trade_logs(rows: list[dict[str, Any]], log_path: Path = TRADE_LOG_FILE) -> None:
    if not rows:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    need_header = not log_path.exists()
    with log_path.open("a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TRADE_LOG_COLUMNS)
        if need_header:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in TRADE_LOG_COLUMNS})


def upsert_nav_history(row: dict[str, Any], nav_path: Path = NAV_HISTORY_FILE) -> pd.DataFrame:
    """依日期寫入或更新淨值紀錄，並自動重算歷史最大回撤 (MDD)。"""
    nav_path.parent.mkdir(parents=True, exist_ok=True)
    if nav_path.exists():
        df = pd.read_csv(nav_path, dtype={"date": str})
        df = df[df["date"] != str(row["date"])].copy()
    else:
        df = pd.DataFrame(columns=NAV_COLUMNS)

    new_df = pd.DataFrame([row])
    df = pd.concat([df, new_df], ignore_index=True).sort_values("date").reset_index(drop=True)

    # 重算截至每一日的累積最大回撤
    arr_3a = df["total_nav"].astype(float).to_numpy()
    arr_bm = df["bm_0050_nav"].astype(float).to_numpy()
    dd_3a = (arr_3a / np.maximum.accumulate(arr_3a) - 1.0) * 100.0
    dd_bm = (arr_bm / np.maximum.accumulate(arr_bm) - 1.0) * 100.0
    df["mdd_3a_pct"] = np.round(dd_3a, 2)
    df["mdd_0050_pct"] = np.round(dd_bm, 2)

    df[NAV_COLUMNS].to_csv(nav_path, index=False, encoding="utf-8-sig")
    return df


def _credit_pending_dividends(
    state: dict[str, Any],
    trade_rows: list[dict[str, Any]],
    as_of_date: str,
) -> int:
    """檢查 0050 與目前持股自建倉以來是否有新除息之現金股息，冪等入帳避免重複計算。"""
    credited: set[str] = set(state.get("credited_dividends", []))
    start_ts = pd.Timestamp(state["start_date"])
    end_ts = pd.Timestamp(as_of_date)
    count = 0

    # 1. 檢查 0050.TW（同時入帳至核心 0050 與虛擬 100% 0050 對照組）
    core_tk = state.get("core_ticker", DEFAULT_CFG.core_ticker)
    try:
        divs = yf.Ticker(core_tk).dividends
        if divs is not None and not divs.empty:
            divs.index = divs.index.tz_localize(None)
            sub = divs[(divs.index > start_ts) & (divs.index <= end_ts)]
            for ex_dt, dps in sub.items():
                key = f"{core_tk}_{ex_dt.strftime('%Y-%m-%d')}"
                if key in credited or float(dps) <= 0:
                    continue
                core_sh = int(state["core"]["shares"])
                bm_sh = int(state["benchmark_0050"]["shares"])
                if core_sh > 0:
                    amt = round(core_sh * float(dps), 2)
                    state["core"]["cash"] = round(state["core"]["cash"] + amt, 2)
                    trade_rows.append(
                        {
                            "date": ex_dt.strftime("%Y-%m-%d"),
                            "account": "CORE_0050",
                            "action": "DIVIDEND",
                            "stock_id": "0050",
                            "name": "元大台灣50",
                            "shares": core_sh,
                            "market_price": round(float(dps), 4),
                            "exec_price": round(float(dps), 4),
                            "gross_ntd": amt,
                            "fee_tax_ntd": 0.0,
                            "net_cash_delta": amt,
                            "realized_pnl": amt,
                            "note": f"自動除息入帳 ({dps:.2f}元/股)",
                        }
                    )
                if bm_sh > 0:
                    bm_amt = round(bm_sh * float(dps), 2)
                    state["benchmark_0050"]["cash"] = round(state["benchmark_0050"]["cash"] + bm_amt, 2)
                credited.add(key)
                count += 1
    except Exception:
        pass

    # 2. 檢查目前衛星持股
    for sid, h in state["satellite"]["holdings"].items():
        tk = h.get("yf_ticker")
        entry_ts = pd.Timestamp(h.get("entry_date", state["start_date"]))
        if not tk or int(h.get("shares", 0)) <= 0:
            continue
        try:
            divs = yf.Ticker(tk).dividends
            if divs is not None and not divs.empty:
                divs.index = divs.index.tz_localize(None)
                sub = divs[(divs.index > entry_ts) & (divs.index <= end_ts)]
                for ex_dt, dps in sub.items():
                    key = f"{tk}_{ex_dt.strftime('%Y-%m-%d')}"
                    if key in credited or float(dps) <= 0:
                        continue
                    sh = int(h["shares"])
                    amt = round(sh * float(dps), 2)
                    state["satellite"]["cash"] = round(state["satellite"]["cash"] + amt, 2)
                    trade_rows.append(
                        {
                            "date": ex_dt.strftime("%Y-%m-%d"),
                            "account": "SAT_F2C",
                            "action": "DIVIDEND",
                            "stock_id": sid,
                            "name": h.get("name", sid),
                            "shares": sh,
                            "market_price": round(float(dps), 4),
                            "exec_price": round(float(dps), 4),
                            "gross_ntd": amt,
                            "fee_tax_ntd": 0.0,
                            "net_cash_delta": amt,
                            "realized_pnl": amt,
                            "note": f"自動除息入帳 ({dps:.2f}元/股)",
                        }
                    )
                    credited.add(key)
                    count += 1
        except Exception:
            pass

    state["credited_dividends"] = sorted(credited)
    return count


def init_paper_portfolio(
    scan: ScanResult,
    initial_capital: float = 1_000_000.0,
    slots: int = DEFAULT_CFG.default_slots,
    slippage_rate: float = DEFAULT_CFG.stock_slippage_rate,
    skip_ids: set[str] | None = None,
    override_prices: dict[str, float] | None = None,
    cfg: Strategy3AConfig = DEFAULT_CFG,
    state_path: Path = STATE_FILE,
    log_path: Path = TRADE_LOG_FILE,
    nav_path: Path = NAV_HISTORY_FILE,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """初始化全新 3A 模擬盤（50% 買進 0050 + 50% 均分買進 F2c 前 N 檔 + 同日啟動虛擬 100% 0050 對照組）。"""
    skip_set = skip_ids or set()
    overrides = override_prices or {}
    trade_date = scan.market_date
    core_px = overrides.get("0050", scan.core_price)

    core_budget = initial_capital * cfg.core_weight
    sat_budget = initial_capital * cfg.sat_weight
    trade_rows: list[dict[str, Any]] = []

    # 1. 核心 50% 買進 0050
    c_sh, c_ep, c_gross, c_fee, c_out = calc_buy_order(
        core_budget, core_px, cfg.etf_fee_rate, 0.0, cfg.min_fee_ntd
    )
    core_cash = round(core_budget - c_out, 2)
    trade_rows.append(
        {
            "date": trade_date,
            "account": "CORE_0050",
            "action": "BUY",
            "stock_id": "0050",
            "name": "元大台灣50",
            "shares": c_sh,
            "market_price": core_px,
            "exec_price": c_ep,
            "gross_ntd": c_gross,
            "fee_tax_ntd": c_fee,
            "net_cash_delta": -c_out,
            "realized_pnl": 0.0,
            "note": "初始建倉 (50% 核心)",
        }
    )

    # 2. 虛擬基準組：100% 同日同價買進 0050
    bm_sh, _, _, _, bm_out = calc_buy_order(
        initial_capital, core_px, cfg.etf_fee_rate, 0.0, cfg.min_fee_ntd
    )
    bm_cash = round(initial_capital - bm_out, 2)

    # 3. 衛星 50% 均分買進 F2c 候選股（若指定 --skip 自動依序由備補遞補）
    pool_df = scan.all_passed
    chosen_rows = []
    if not pool_df.empty:
        for _, r in pool_df.iterrows():
            if str(r["stock_id"]) in skip_set:
                continue
            chosen_rows.append(r.to_dict())
            if len(chosen_rows) >= slots:
                break

    sat_cash = sat_budget
    holdings: dict[str, dict[str, Any]] = {}
    if chosen_rows:
        per_budget = sat_cash / len(chosen_rows)
        for item in chosen_rows:
            sid = str(item["stock_id"])
            px = overrides.get(sid, float(item["close"]))
            sh, ep, gross, fee, out = calc_buy_order(
                per_budget, px, cfg.stock_fee_rate, slippage_rate, cfg.min_fee_ntd
            )
            if sh <= 0:
                continue
            sat_cash = round(sat_cash - out, 2)
            holdings[sid] = {
                "name": item["name"],
                "yf_ticker": item["yf_ticker"],
                "shares": sh,
                "entry_price": ep,
                "entry_cost_total": out,
                "entry_date": trade_date,
                "last_price": px,
            }
            trade_rows.append(
                {
                    "date": trade_date,
                    "account": "SAT_F2C",
                    "action": "BUY",
                    "stock_id": sid,
                    "name": item["name"],
                    "shares": sh,
                    "market_price": px,
                    "exec_price": ep,
                    "gross_ntd": gross,
                    "fee_tax_ntd": fee,
                    "net_cash_delta": -out,
                    "realized_pnl": 0.0,
                    "note": f"初始建倉 (#{item['rank']} YoY {item['yoy_pct']:+.1f}%)",
                }
            )

    state: dict[str, Any] = {
        "strategy": "3A (50% 0050 + 50% F2c 月營收創高動能)",
        "start_date": trade_date,
        "initial_capital": round(initial_capital, 2),
        "slots": slots,
        "slippage_rate": slippage_rate,
        "core_ticker": cfg.core_ticker,
        "last_rebalance_ym": f"{scan.rev_ym[0]}-{scan.rev_ym[1]:02d}",
        "last_annual_rebalance_year": int(trade_date[:4]),
        "core": {
            "shares": c_sh,
            "avg_cost": c_ep,
            "cost_total": c_out,
            "cash": core_cash,
            "last_price": core_px,
        },
        "satellite": {
            "cash": sat_cash,
            "holdings": holdings,
        },
        "benchmark_0050": {
            "shares": bm_sh,
            "avg_cost": c_ep,
            "cash": bm_cash,
            "last_price": core_px,
        },
        "credited_dividends": [],
    }

    # 重置舊紀錄檔（全新模擬盤）
    if log_path.exists():
        log_path.unlink()
    if nav_path.exists():
        nav_path.unlink()

    save_state(state, state_path)
    append_trade_logs(trade_rows, log_path)
    _record_nav_snapshot(state, trade_date, nav_path)
    return state, trade_rows


def execute_monthly_rebalance(
    state: dict[str, Any],
    scan: ScanResult,
    dry_run: bool = False,
    slippage_rate: float | None = None,
    skip_ids: set[str] | None = None,
    override_prices: dict[str, float] | None = None,
    cfg: Strategy3AConfig = DEFAULT_CFG,
    state_path: Path = STATE_FILE,
    log_path: Path = TRADE_LOG_FILE,
    nav_path: Path = NAV_HISTORY_FILE,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    執行每月 F2c 衛星換股（只賣淘汰股、續留不動省稅、釋出現金均分買進新股）。
    """
    st = json.loads(json.dumps(state))  # deep copy，確保 dry_run 不污染原狀態
    slip = state.get("slippage_rate", cfg.stock_slippage_rate) if slippage_rate is None else slippage_rate
    skip_set = skip_ids or set()
    overrides = override_prices or {}
    trade_date = scan.market_date
    slots = int(st.get("slots", cfg.default_slots))

    trade_rows: list[dict[str, Any]] = []
    if not dry_run:
        _credit_pending_dividends(st, trade_rows, trade_date)

    # 更新 0050 最新價格
    core_px = overrides.get("0050", scan.core_price)
    st["core"]["last_price"] = core_px
    st["benchmark_0050"]["last_price"] = core_px

    holdings = st["satellite"]["holdings"]
    actions = diff_actions(scan, holdings)

    # 1. 賣出被淘汰持股
    for item in actions["sell"]:
        sid = str(item["stock_id"])
        if sid not in holdings:
            continue
        h = holdings[sid]
        sh = int(h["shares"])
        px = overrides.get(sid, float(item["close"]))
        ep, gross, fee_tax, net_in = calc_sell_order(
            sh, px, cfg.stock_fee_rate, cfg.stock_tax_rate, slip, cfg.min_fee_ntd
        )
        cost_total = float(h.get("entry_cost_total", sh * float(h.get("entry_price", px))))
        pnl = round(net_in - cost_total, 2)
        st["satellite"]["cash"] = round(st["satellite"]["cash"] + net_in, 2)
        del holdings[sid]
        trade_rows.append(
            {
                "date": trade_date,
                "account": "SAT_F2C",
                "action": "SELL",
                "stock_id": sid,
                "name": h.get("name", sid),
                "shares": sh,
                "market_price": px,
                "exec_price": ep,
                "gross_ntd": gross,
                "fee_tax_ntd": fee_tax,
                "net_cash_delta": net_in,
                "realized_pnl": pnl,
                "note": "月換股淘汰出場",
            }
        )

    # 更新續留持股最新市價
    for item in actions["keep"]:
        sid = str(item["stock_id"])
        if sid in holdings:
            holdings[sid]["last_price"] = overrides.get(sid, float(item["close"]))

    # 2. 用目前衛星現金均分買進新入選股（若指定 --skip 自動由備補遞補）
    need = max(0, slots - len(holdings))
    buy_queue = []
    if need > 0 and not scan.all_passed.empty:
        for _, r in scan.all_passed.iterrows():
            sid = str(r["stock_id"])
            if sid in holdings or sid in skip_set:
                continue
            buy_queue.append(r.to_dict())
            if len(buy_queue) >= need:
                break

    if buy_queue and st["satellite"]["cash"] > 5000.0:
        for idx, item in enumerate(buy_queue):
            rem = len(buy_queue) - idx
            alloc = st["satellite"]["cash"] / rem
            sid = str(item["stock_id"])
            px = overrides.get(sid, float(item["close"]))
            sh, ep, gross, fee, out = calc_buy_order(
                alloc, px, cfg.stock_fee_rate, slip, cfg.min_fee_ntd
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
                "entry_date": trade_date,
                "last_price": px,
            }
            trade_rows.append(
                {
                    "date": trade_date,
                    "account": "SAT_F2C",
                    "action": "BUY",
                    "stock_id": sid,
                    "name": item["name"],
                    "shares": sh,
                    "market_price": px,
                    "exec_price": ep,
                    "gross_ntd": gross,
                    "fee_tax_ntd": fee,
                    "net_cash_delta": -out,
                    "realized_pnl": 0.0,
                    "note": f"月換股新買進 (#{item['rank']} YoY {item['yoy_pct']:+.1f}%)",
                }
            )

    st["last_rebalance_ym"] = f"{scan.rev_ym[0]}-{scan.rev_ym[1]:02d}"

    if not dry_run:
        save_state(st, state_path)
        append_trade_logs(trade_rows, log_path)
        _record_nav_snapshot(st, trade_date, nav_path)
    return st, trade_rows


def execute_annual_rebalance(
    state: dict[str, Any],
    dry_run: bool = False,
    cfg: Strategy3AConfig = DEFAULT_CFG,
    state_path: Path = STATE_FILE,
    log_path: Path = TRADE_LOG_FILE,
    nav_path: Path = NAV_HISTORY_FILE,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """
    年度再平衡（每年 1 月將核心 0050 與衛星 F2c 資金總額調回 50% / 50%）：
    - 若 0050 過重：賣出超額 0050 並將現金撥入衛星帳戶（供下次月換股均分投入）。
    - 若衛星過重：先動用衛星現金，不足則依比例微幅減碼各衛星持股，將資金買進 0050。
    """
    st = json.loads(json.dumps(state))
    # 先抓最新報價
    st, snap = refresh_mark_to_market(st, persist=False, cfg=cfg)
    trade_date = snap["date"]
    core_nav = snap["core_nav"]
    sat_nav = snap["sat_nav"]
    total_nav = snap["total_nav"]
    target_core = total_nav * cfg.core_weight
    diff = target_core - core_nav  # >0 需補買 0050；<0 需賣出部分 0050 轉現金到衛星

    if abs(diff) < total_nav * 0.01:
        return st, [], f"目前核心比例 {core_nav/total_nav*100:.1f}% 已接近 50%（偏離小於 1%），無需再平衡。"

    trade_rows: list[dict[str, Any]] = []
    core_px = float(st["core"]["last_price"])
    slip = float(st.get("slippage_rate", cfg.stock_slippage_rate))

    if diff < 0:
        # 賣出超額 0050 → 現金轉入衛星帳戶
        need_cash = -diff
        sell_sh = min(int(st["core"]["shares"]), int(need_cash // core_px))
        if sell_sh > 0:
            ep, gross, fee_tax, net_in = calc_sell_order(
                sell_sh, core_px, cfg.etf_fee_rate, cfg.etf_tax_rate, 0.0, cfg.min_fee_ntd
            )
            avg_c = float(st["core"].get("avg_cost", core_px))
            pnl = round(net_in - sell_sh * avg_c, 2)
            st["core"]["shares"] = int(st["core"]["shares"]) - sell_sh
            st["satellite"]["cash"] = round(st["satellite"]["cash"] + net_in, 2)
            trade_rows.append(
                {
                    "date": trade_date,
                    "account": "CORE_0050",
                    "action": "ANNUAL_REBAL_SELL",
                    "stock_id": "0050",
                    "name": "元大台灣50",
                    "shares": sell_sh,
                    "market_price": core_px,
                    "exec_price": ep,
                    "gross_ntd": gross,
                    "fee_tax_ntd": fee_tax,
                    "net_cash_delta": net_in,
                    "realized_pnl": pnl,
                    "note": "年度再平衡：賣出超額 0050 撥入衛星帳戶",
                }
            )
        msg = f"年度再平衡完成：賣出 0050 共 {sell_sh:,} 股，撥入衛星帳戶 NT${net_in:,.0f}。"
    else:
        # 衛星過重 → 從衛星籌措 diff 資金買進 0050
        raised = 0.0
        use_sat_cash = min(st["satellite"]["cash"], diff)
        if use_sat_cash > 0:
            st["satellite"]["cash"] = round(st["satellite"]["cash"] - use_sat_cash, 2)
            raised += use_sat_cash

        still_need = diff - raised
        if still_need > 1000.0 and st["satellite"]["holdings"]:
            sat_eq = sum(int(h["shares"]) * float(h["last_price"]) for h in st["satellite"]["holdings"].values())
            trim_ratio = min(0.95, still_need / max(sat_eq, 1.0))
            for sid, h in list(st["satellite"]["holdings"].items()):
                sh_all = int(h["shares"])
                sell_sh = int(round(sh_all * trim_ratio))
                if sell_sh <= 0:
                    continue
                px = float(h["last_price"])
                ep, gross, fee_tax, net_in = calc_sell_order(
                    sell_sh, px, cfg.stock_fee_rate, cfg.stock_tax_rate, slip, cfg.min_fee_ntd
                )
                unit_cost = float(h.get("entry_cost_total", sh_all * float(h["entry_price"]))) / max(sh_all, 1)
                pnl = round(net_in - sell_sh * unit_cost, 2)
                h["shares"] = sh_all - sell_sh
                h["entry_cost_total"] = round(max(0.0, float(h.get("entry_cost_total", 0.0)) - sell_sh * unit_cost), 2)
                if h["shares"] <= 0:
                    del st["satellite"]["holdings"][sid]
                raised += net_in
                trade_rows.append(
                    {
                        "date": trade_date,
                        "account": "SAT_F2C",
                        "action": "ANNUAL_REBAL_TRIM",
                        "stock_id": sid,
                        "name": h.get("name", sid),
                        "shares": sell_sh,
                        "market_price": px,
                        "exec_price": ep,
                        "gross_ntd": gross,
                        "fee_tax_ntd": fee_tax,
                        "net_cash_delta": net_in,
                        "realized_pnl": pnl,
                        "note": "年度再平衡：等比例減碼撥回核心 0050",
                    }
                )

        # 用籌措到的資金 + 核心既有利息現金買進 0050
        buy_budget = raised + st["core"]["cash"]
        b_sh, b_ep, b_gross, b_fee, b_out = calc_buy_order(
            buy_budget, core_px, cfg.etf_fee_rate, 0.0, cfg.min_fee_ntd
        )
        st["core"]["cash"] = round(buy_budget - b_out, 2)
        if b_sh > 0:
            old_sh = int(st["core"]["shares"])
            old_cost = old_sh * float(st["core"].get("avg_cost", core_px))
            new_sh = old_sh + b_sh
            st["core"]["shares"] = new_sh
            st["core"]["avg_cost"] = round((old_cost + b_out) / max(new_sh, 1), 4)
            trade_rows.append(
                {
                    "date": trade_date,
                    "account": "CORE_0050",
                    "action": "ANNUAL_REBAL_BUY",
                    "stock_id": "0050",
                    "name": "元大台灣50",
                    "shares": b_sh,
                    "market_price": core_px,
                    "exec_price": b_ep,
                    "gross_ntd": b_gross,
                    "fee_tax_ntd": b_fee,
                    "net_cash_delta": -b_out,
                    "realized_pnl": 0.0,
                    "note": "年度再平衡：加碼 0050 恢復 50% 核心",
                }
            )
        msg = f"年度再平衡完成：由衛星撥回資金買進 0050 共 {b_sh:,} 股 (NT${b_out:,.0f})。"

    st["last_annual_rebalance_year"] = int(trade_date[:4])
    if not dry_run:
        save_state(st, state_path)
        append_trade_logs(trade_rows, log_path)
        _record_nav_snapshot(st, trade_date, nav_path)
    return st, trade_rows, msg


def _compute_nav_dict(state: dict[str, Any], as_of_date: str) -> dict[str, Any]:
    init_cap = float(state["initial_capital"])
    core_nav = int(state["core"]["shares"]) * float(state["core"]["last_price"]) + float(state["core"]["cash"])
    sat_eq = sum(
        int(h["shares"]) * float(h.get("last_price", h["entry_price"]))
        for h in state["satellite"]["holdings"].values()
    )
    sat_nav = sat_eq + float(state["satellite"]["cash"])
    total_nav = core_nav + sat_nav

    bm_nav = int(state["benchmark_0050"]["shares"]) * float(state["benchmark_0050"]["last_price"]) + float(
        state["benchmark_0050"]["cash"]
    )

    ret_3a = (total_nav / init_cap - 1.0) * 100.0
    ret_bm = (bm_nav / init_cap - 1.0) * 100.0
    return {
        "date": as_of_date,
        "total_nav": round(total_nav, 2),
        "core_nav": round(core_nav, 2),
        "sat_nav": round(sat_nav, 2),
        "core_weight_pct": round(core_nav / max(total_nav, 1.0) * 100.0, 2),
        "ret_3a_pct": round(ret_3a, 2),
        "bm_0050_nav": round(bm_nav, 2),
        "ret_0050_pct": round(ret_bm, 2),
        "excess_pct": round(ret_3a - ret_bm, 2),
        "mdd_3a_pct": 0.0,
        "mdd_0050_pct": 0.0,
    }


def _record_nav_snapshot(state: dict[str, Any], as_of_date: str, nav_path: Path = NAV_HISTORY_FILE) -> dict[str, Any]:
    snap = _compute_nav_dict(state, as_of_date)
    df = upsert_nav_history(snap, nav_path)
    last = df.iloc[-1]
    snap["mdd_3a_pct"] = float(last["mdd_3a_pct"])
    snap["mdd_0050_pct"] = float(last["mdd_0050_pct"])
    return snap


def refresh_mark_to_market(
    state: dict[str, Any],
    persist: bool = True,
    cfg: Strategy3AConfig = DEFAULT_CFG,
    state_path: Path = STATE_FILE,
    log_path: Path = TRADE_LOG_FILE,
    nav_path: Path = NAV_HISTORY_FILE,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """只抓取 0050 與目前持股最新收盤價（約 2 秒），逐日盯市更新模擬盤損益並自動檢查除息。"""
    st = json.loads(json.dumps(state))
    core_tk = st.get("core_ticker", cfg.core_ticker)
    tickers = [core_tk] + [h["yf_ticker"] for h in st["satellite"]["holdings"].values() if h.get("yf_ticker")]
    ohlcv = fetch_yf_ohlcv_batch(tickers, lookback_cal_days=20)

    core_df = ohlcv.get(core_tk)
    if core_df is not None and not core_df.empty:
        as_of = pd.Timestamp(core_df["date"].iloc[-1]).strftime("%Y-%m-%d")
        c_px = round(float(core_df["close"].iloc[-1]), 2)
        st["core"]["last_price"] = c_px
        st["benchmark_0050"]["last_price"] = c_px
    else:
        as_of = dt.date.today().strftime("%Y-%m-%d")

    for sid, h in st["satellite"]["holdings"].items():
        tk = h.get("yf_ticker")
        df_s = ohlcv.get(tk) if tk else None
        if df_s is not None and not df_s.empty:
            h["last_price"] = round(float(df_s["close"].iloc[-1]), 2)

    div_rows: list[dict[str, Any]] = []
    _credit_pending_dividends(st, div_rows, as_of)

    if persist:
        save_state(st, state_path)
        append_trade_logs(div_rows, log_path)
        snap = _record_nav_snapshot(st, as_of, nav_path)
    else:
        snap = _compute_nav_dict(st, as_of)
    return st, snap


def save_scan_report_md(scan: ScanResult, state: dict[str, Any] | None = None) -> Path:
    """輸出可讀性極高的 Markdown 選股戰報到 reports/ 目錄。"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / f"scan_{scan.market_date}.md"
    lines = [
        f"# 3A 選股雷達戰報（行情日：{scan.market_date}）",
        "",
        f"- 掃描時間：`{scan.scan_time}`",
        f"- 採用月營收月份：**`{scan.rev_ym[0]}-{scan.rev_ym[1]:02d}`**（全市場 {scan.total_meta_stocks} 檔 → 營收達標 {scan.rev_pass_count} 檔 → 價量均線全通過 **{scan.final_pass_count}** 檔）",
        f"- `0050.TW` 最新收盤價：**`{scan.core_price:.2f}`**",
        "",
    ]
    if scan.warnings:
        lines.append("## ⚠️ 注意事項")
        for w in scan.warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.append("## 🏆 本月目標持股清單（F2c 月營收創高＋動能）")
    lines.append("| 排名 | 代號 | 名稱 | 市場 | 收盤價 | 當日% | 60日動能% | 月營收YoY% | 近3/12月營收比 | 20日均量(張) | 20日均額(百萬) | 備註 |")
    lines.append("|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|:---|")
    for _, r in scan.top_picks.iterrows():
        note = "⚠️ 今日漲停(明早恐買不到)" if r["limit_up_warn"] else ""
        lines.append(
            f"| {int(r['rank'])} | {r['stock_id']} | {r['name']} | {r['market']} | {r['close']:.2f} | "
            f"{r['ret1_pct']:+.2f}% | {r['ret60_pct']:+.1f}% | {r['yoy_pct']:+.1f}% | {r['rev_3_12']:.2f} | "
            f"{int(r['vol20_lots']):,} | {r['val20_m']:.1f} | {note} |"
        )
    lines.append("")

    if not scan.backup_picks.empty:
        lines.append("## 🟡 備補名單（若目標股明早開盤漲停鎖死，依序遞補）")
        lines.append("| 排名 | 代號 | 名稱 | 收盤價 | 60日動能% | 月營收YoY% | 近3/12月營收比 |")
        lines.append("|:---:|:---:|:---:|---:|---:|---:|---:|")
        for _, r in scan.backup_picks.iterrows():
            lines.append(
                f"| {int(r['rank'])} | {r['stock_id']} | {r['name']} | {r['close']:.2f} | "
                f"{r['ret60_pct']:+.1f}% | {r['yoy_pct']:+.1f}% | {r['rev_3_12']:.2f} |"
            )
        lines.append("")

    if state is not None:
        acts = diff_actions(scan, state["satellite"]["holdings"])
        lines.append("## 📋 與目前模擬盤比對：本月操作清單")
        lines.append(f"- **⚪ 續抱不動（省 0.3% 證交稅）**：{', '.join(f'{x['stock_id']} {x['name']}' for x in acts['keep']) or '無'}")
        lines.append(f"- **🔴 淘汰賣出**：{', '.join(f'{x['stock_id']} {x['name']}' for x in acts['sell']) or '無'}")
        lines.append(f"- **🟢 新買進**：{', '.join(f'{x['stock_id']} {x['name']}' for x in acts['buy']) or '無'}")
        lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")
    return out
