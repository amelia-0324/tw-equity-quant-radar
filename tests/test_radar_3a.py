"""路線 3A 選股雷達與模擬盤記帳引擎自動化單元測試。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from radar_3a.config import DEFAULT_CFG
from radar_3a.paper_ledger import (
    calc_buy_order,
    calc_sell_order,
    execute_monthly_rebalance,
    init_paper_portfolio,
)
from radar_3a.strategy_3a import (
    ScanResult,
    compute_revenue_signals,
    diff_actions,
    evaluate_price_and_rank,
)


def _make_rev_df(stock_id: str, revenues: list[float], yoy_last: float = 30.0) -> pd.DataFrame:
    rows = []
    # 建 13 個月：2025-11 .. 2026-11
    y, m = 2025, 11
    for idx, rev in enumerate(revenues):
        rows.append(
            {
                "stock_id": stock_id,
                "mops_name": f"測試{stock_id}",
                "year": y,
                "month": m,
                "revenue_k": rev,
                "mom_pct": 5.0,
                "yoy_pct": yoy_last if idx == len(revenues) - 1 else 10.0,
                "cum_yoy_pct": 15.0,
            }
        )
        m += 1
        if m > 12:
            m = 1
            y += 1
    return pd.DataFrame(rows)


def _make_ohlcv(
    n_days: int = 150,
    start_price: float = 100.0,
    daily_growth: float = 0.002,
    volume: float = 1_000_000.0,
    glitch_idx: int | None = None,
) -> pd.DataFrame:
    dates = pd.bdate_range(end="2026-12-18", periods=n_days)
    prices = [start_price * ((1.0 + daily_growth) ** i) for i in range(n_days)]
    if glitch_idx is not None:
        prices[glitch_idx] = prices[glitch_idx - 1] * 1.25  # +25% 假跳空
    arr = np.array(prices, dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": arr,
            "high": arr * 1.01,
            "low": arr * 0.99,
            "close": arr,
            "volume": np.full(n_days, volume, dtype=float),
        }
    )


def test_revenue_signals_12m_high_and_yoy_filter():
    # A: 創 12 月新高且 YoY=+30% 且近 3 月 > 近 12 月 -> 通過
    df_a = _make_rev_df("2330", [100] * 10 + [120, 130, 150], yoy_last=30.0)
    # B: 創高但 YoY=+10% (<15%) -> 淘汰
    df_b = _make_rev_df("2317", [100] * 10 + [120, 130, 150], yoy_last=10.0)
    # C: YoY=+40% 但近 12 個月內曾有 200（沒創 12 月新高）-> 淘汰
    df_c = _make_rev_df("2454", [100, 100, 200] + [100] * 9 + [150], yoy_last=40.0)

    rev_all = pd.concat([df_a, df_b, df_c], ignore_index=True)
    res = compute_revenue_signals(rev_all, (2026, 11), DEFAULT_CFG).set_index("stock_id")
    assert bool(res.loc["2330", "rev_pass"]) is True
    assert bool(res.loc["2317", "rev_pass"]) is False
    assert bool(res.loc["2454", "rev_pass"]) is False


def test_price_filter_blocks_glitch_and_ranks_correctly():
    rev_passed = pd.DataFrame(
        [
            {"stock_id": "1001", "mops_name": "強勢A", "yoy_pct": 50.0, "mom_pct": 10.0, "rev_3_12": 1.40},
            {"stock_id": "1002", "mops_name": "次強B", "yoy_pct": 25.0, "mom_pct": 5.0, "rev_3_12": 1.15},
            {"stock_id": "1003", "mops_name": "假跳空C", "yoy_pct": 80.0, "mom_pct": 20.0, "rev_3_12": 1.80},
            {"stock_id": "1004", "mops_name": "無量D", "yoy_pct": 60.0, "mom_pct": 10.0, "rev_3_12": 1.50},
        ]
    )
    meta = pd.DataFrame(
        [
            {"stock_id": "1001", "name": "強勢A", "market": "twse", "yf_ticker": "1001.TW"},
            {"stock_id": "1002", "name": "次強B", "market": "tpex", "yf_ticker": "1002.TWO"},
            {"stock_id": "1003", "name": "假跳空C", "market": "twse", "yf_ticker": "1003.TW"},
            {"stock_id": "1004", "name": "無量D", "market": "twse", "yf_ticker": "1004.TW"},
        ]
    )
    ohlcv = {
        "1001.TW": _make_ohlcv(start_price=100.0, daily_growth=0.004, volume=800_000),
        "1002.TWO": _make_ohlcv(start_price=60.0, daily_growth=0.002, volume=800_000),
        "1003.TW": _make_ohlcv(start_price=100.0, daily_growth=0.003, volume=800_000, glitch_idx=130),
        "1004.TW": _make_ohlcv(start_price=100.0, daily_growth=0.003, volume=100_000),  # <500張
    }
    ranked = evaluate_price_and_rank(rev_passed, meta, ohlcv, pd.Timestamp("2026-12-18"), DEFAULT_CFG)
    assert ranked["stock_id"].tolist() == ["1001", "1002"]
    assert int(ranked.iloc[0]["rank"]) == 1


def test_buy_sell_cost_math_never_overspends():
    sh, ep, gross, fee, out = calc_buy_order(50_000.0, 100.0, 0.001425, 0.0015, 20.0)
    assert sh > 0
    assert out <= 50_000.0
    assert abs(ep - 100.15) < 1e-4
    assert fee >= 20.0

    s_ep, s_gross, s_ft, net_in = calc_sell_order(sh, 110.0, 0.001425, 0.0030, 0.0015, 20.0)
    assert abs(s_ep - 109.835) < 1e-3
    assert net_in == pytest.approx(s_gross - s_ft, abs=0.05)


def test_paper_ledger_init_keep_retained_and_skip_backup(tmp_path: Path):
    state_p = tmp_path / "state.json"
    log_p = tmp_path / "log.csv"
    nav_p = tmp_path / "nav.csv"

    picks1 = pd.DataFrame(
        [
            {"rank": 1, "stock_id": "1001", "name": "股A", "yf_ticker": "1001.TW", "close": 100.0, "yoy_pct": 50.0, "limit_up_warn": False},
            {"rank": 2, "stock_id": "1002", "name": "股B", "yf_ticker": "1002.TW", "close": 50.0, "yoy_pct": 40.0, "limit_up_warn": False},
            {"rank": 3, "stock_id": "1003", "name": "股C", "yf_ticker": "1003.TW", "close": 80.0, "yoy_pct": 30.0, "limit_up_warn": False},
        ]
    )
    scan1 = ScanResult(
        scan_time="2026-12-15 16:00:00",
        market_date="2026-12-15",
        rev_ym=(2026, 11),
        total_meta_stocks=1800,
        rev_pass_count=200,
        final_pass_count=3,
        core_price=60.0,
        core_date="2026-12-15",
        top_picks=picks1.head(2),
        backup_picks=picks1.iloc[2:3],
        all_passed=picks1,
        held_prices={},
    )

    # 初始化 2 檔衛星，跳過 1001（模擬開盤漲停買不到）→ 應該自動改買 1002 與備補 1003！
    st, rows = init_paper_portfolio(
        scan1, initial_capital=1_000_000.0, slots=2, skip_ids={"1001"},
        state_path=state_p, log_path=log_p, nav_path=nav_p,
    )
    assert set(st["satellite"]["holdings"].keys()) == {"1002", "1003"}
    assert st["core"]["shares"] > 0
    assert st["benchmark_0050"]["shares"] > st["core"]["shares"]

    # 下個月換股：目標變成 [1002, 1004] → 1002 應續抱不動（零賣出零買進省稅），賣出 1003，買進 1004！
    picks2 = pd.DataFrame(
        [
            {"rank": 1, "stock_id": "1002", "name": "股B", "yf_ticker": "1002.TW", "close": 55.0, "yoy_pct": 45.0, "limit_up_warn": False},
            {"rank": 2, "stock_id": "1004", "name": "股D", "yf_ticker": "1004.TW", "close": 120.0, "yoy_pct": 60.0, "limit_up_warn": False},
        ]
    )
    scan2 = ScanResult(
        scan_time="2027-01-15 16:00:00",
        market_date="2027-01-15",
        rev_ym=(2026, 12),
        total_meta_stocks=1800,
        rev_pass_count=200,
        final_pass_count=2,
        core_price=62.0,
        core_date="2027-01-15",
        top_picks=picks2,
        backup_picks=pd.DataFrame(),
        all_passed=picks2,
        held_prices={"1003": {"name": "股C", "close": 90.0, "limit_down_warn": False}},
    )
    acts = diff_actions(scan2, st["satellite"]["holdings"])
    assert [x["stock_id"] for x in acts["keep"]] == ["1002"]
    assert [x["stock_id"] for x in acts["sell"]] == ["1003"]
    assert [x["stock_id"] for x in acts["buy"]] == ["1004"]

    # Dry-run 絕不可修改原狀態檔
    orig_1002_sh = st["satellite"]["holdings"]["1002"]["shares"]
    st_dry, dry_rows = execute_monthly_rebalance(
        st, scan2, dry_run=True, state_path=state_p, log_path=log_p, nav_path=nav_p
    )
    assert len(dry_rows) == 2  # 1 賣(1003) + 1 買(1004)，1002 完全不動！
    assert set(st_dry["satellite"]["holdings"].keys()) == {"1002", "1004"}
    assert st_dry["satellite"]["holdings"]["1002"]["shares"] == orig_1002_sh
    assert "1003" in st["satellite"]["holdings"]  # 原 dict 未被污染


def test_dashboard_fastapi_routes():
    from fastapi.testclient import TestClient
    from dashboard_server import app

    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "路線 3A" in r_home.text

    r_ov = client.get("/api/overview")
    assert r_ov.status_code == 200
    data = r_ov.json()
    assert "has_portfolio" in data
    assert "backtest_ref" in data
    assert len(data["backtest_ref"]["yearly"]) == 8


def test_auto_runner_next_open_limit_up_and_limit_down_handling(tmp_path: Path):
    from radar_3a.auto_runner import (
        catchup_mark_to_market_history,
        execute_pending_orders_at_next_open,
    )

    # 建初始狀態：持有 0050 + 1001(正常可賣) + 1002(明日一字跌停鎖死賣不掉!)
    state = {
        "strategy": "3A",
        "start_date": "2027-01-15",
        "initial_capital": 1_000_000.0,
        "slots": 2,
        "slippage_rate": 0.0015,
        "core_ticker": "0050.TW",
        "last_rebalance_ym": "2026-11",
        "last_annual_rebalance_year": 2027,
        "core": {"shares": 5000, "avg_cost": 100.0, "cost_total": 500000.0, "cash": 0.0, "last_price": 100.0},
        "satellite": {
            "cash": 50000.0,
            "holdings": {
                "1001": {"name": "股A", "yf_ticker": "1001.TW", "shares": 2000, "entry_price": 100.0, "entry_cost_total": 200000.0, "entry_date": "2026-12-21", "last_price": 100.0},
                "1002": {"name": "跌停B", "yf_ticker": "1002.TW", "shares": 2000, "entry_price": 100.0, "entry_cost_total": 200000.0, "entry_date": "2026-12-21", "last_price": 100.0},
            },
        },
        "benchmark_0050": {"shares": 10000, "avg_cost": 100.0, "cash": 0.0, "last_price": 100.0},
        "credited_dividends": [],
    }
    pending = {
        "signal_date": "2027-01-15",
        "rev_ym": "2026-12",
        "annual_rebalance": False,
        "sell_list": [
            {"stock_id": "1001", "name": "股A", "yf_ticker": "1001.TW"},
            {"stock_id": "1002", "name": "跌停B", "yf_ticker": "1002.TW"},
        ],
        "buy_candidates": [
            {"rank": 1, "stock_id": "2001", "name": "漲停C", "yf_ticker": "2001.TW", "yoy_pct": 90.0},
            {"rank": 2, "stock_id": "2002", "name": "備補D", "yf_ticker": "2002.TW", "yoy_pct": 50.0},
        ],
    }

    d1, d2 = pd.Timestamp("2027-01-15"), pd.Timestamp("2027-01-18")
    ohlcv = {
        "0050.TW": pd.DataFrame([
            {"date": d1, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e7},
            {"date": d2, "open": 101.0, "high": 102.0, "low": 100.5, "close": 102.0, "volume": 1e7},
        ]),
        "1001.TW": pd.DataFrame([
            {"date": d1, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6},
            {"date": d2, "open": 105.0, "high": 106.0, "low": 104.0, "close": 106.0, "volume": 1e6},
        ]),
        # 1002 於 d2 一字跌停鎖死 (90.0, H==L) -> 不可賣出，應自動延至下個交易日！
        "1002.TW": pd.DataFrame([
            {"date": d1, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6},
            {"date": d2, "open": 90.0, "high": 90.0, "low": 90.0, "close": 90.0, "volume": 1000},
        ]),
        # 2001 於 d2 開盤漲停 (+10%) -> 不可買進，應自動跳過改買備補 2002！
        "2001.TW": pd.DataFrame([
            {"date": d1, "open": 50.0, "high": 51.0, "low": 49.0, "close": 50.0, "volume": 1e6},
            {"date": d2, "open": 55.0, "high": 55.0, "low": 55.0, "close": 55.0, "volume": 5e5},
        ]),
        "2002.TW": pd.DataFrame([
            {"date": d1, "open": 80.0, "high": 81.0, "low": 79.0, "close": 80.0, "volume": 1e6},
            {"date": d2, "open": 81.0, "high": 83.0, "low": 80.5, "close": 82.0, "volume": 1e6},
        ]),
    }

    new_st, next_pend, trades, summary = execute_pending_orders_at_next_open(state, pending, ohlcv, d2)
    # 1001 應依 d2 開盤價 105.0 賣出；1002 跌停鎖死留在持股與 next_pend；2001 開盤漲停被跳過，改依開盤價 81.0 買入 2002！
    assert "1001" not in new_st["satellite"]["holdings"]
    assert "1002" in new_st["satellite"]["holdings"]
    assert "2001" not in new_st["satellite"]["holdings"]
    assert "2002" in new_st["satellite"]["holdings"]
    assert next_pend is not None and next_pend["sell_list"][0]["stock_id"] == "1002"
    sell_tr = [t for t in trades if t["action"] == "SELL"][0]
    buy_tr = [t for t in trades if t["action"] == "BUY"][0]
    assert sell_tr["market_price"] == 105.0
    assert buy_tr["market_price"] == 81.0

    # 測試補算遺漏交易日淨值
    nav_p = tmp_path / "nav.csv"
    log_p = tmp_path / "log.csv"
    _, snap, n_days = catchup_mark_to_market_history(new_st, ohlcv, nav_path=nav_p, log_path=log_p)
    assert n_days == 2
    assert snap["date"] == "2027-01-18"


