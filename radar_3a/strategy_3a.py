"""
路線 3A（F2c 月營收創高＋動能）核心選股與換股建議引擎。
完全忠實鎖定回測驗證之 6 條規則，不做任何事後微調：
1. 營收創近 12 個月新高 (>= 99.9% max12) & YoY >= +15% & 近3月均/近12月均 > 1.0
2. 近 20 日均量 >= 500 張 且 均額 >= 2,000 萬台幣
3. 最新收盤價 > MA20 且 > MA60 且 > MA120
4. 最新成交量 > 0 且近 65 交易日無單日 > ±10.5% 異常跳空（減資/資料斷層防堵）
5. 評分排序：rank_pct(近3月/近12月均營收) + rank_pct(近60日報酬率)
6. 與現有模擬盤持股比對，自動產出：買進 / 續抱(省0.3%稅) / 淘汰賣出 / 備補清單(#N+1..#N+5)
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import DEFAULT_CFG, Strategy3AConfig
from .data_fetcher import (
    fetch_recent_mops_revenue,
    fetch_stock_metadata,
    fetch_yf_ohlcv_batch,
)


@dataclass
class ScanResult:
    scan_time: str
    market_date: str
    rev_ym: tuple[int, int]
    total_meta_stocks: int
    rev_pass_count: int
    final_pass_count: int
    core_price: float
    core_date: str
    top_picks: pd.DataFrame          # 前 N 檔目標持股
    backup_picks: pd.DataFrame       # 第 N+1 ~ N+5 檔遞補名單（遇開盤漲停鎖死時使用）
    all_passed: pd.DataFrame         # 全部通過條件之排序表
    held_prices: dict[str, dict]     # 目前既有持股的最新報價與異常檢查
    warnings: list[str] = field(default_factory=list)


def compute_revenue_signals(
    rev_df: pd.DataFrame,
    latest_ym: tuple[int, int],
    cfg: Strategy3AConfig = DEFAULT_CFG,
) -> pd.DataFrame:
    """純函式：從歷史月營收 DataFrame 計算每個股票的最新營收動能與是否通過營收門檻。"""
    df = (
        rev_df.sort_values(["stock_id", "year", "month"])
        .drop_duplicates(["stock_id", "year", "month"], keep="last")
        .copy()
    )
    grp = df.groupby("stock_id")["revenue_k"]
    df["ma3"] = grp.transform(lambda s: s.rolling(3, min_periods=3).mean())
    df["ma12"] = grp.transform(lambda s: s.rolling(12, min_periods=9).mean())
    df["rev_3_12"] = df["ma3"] / df["ma12"].replace(0, np.nan)
    df["max12"] = grp.transform(lambda s: s.rolling(12, min_periods=6).max())
    df["is_12m_high"] = df["revenue_k"] >= df["max12"] * 0.999
    df["yoy_dec"] = (df["yoy_pct"] / 100.0).clip(-1.0, 5.0)

    yr, mo = latest_ym
    cur = df[(df["year"] == yr) & (df["month"] == mo)].copy()
    cond = (
        np.isfinite(cur["rev_3_12"])
        & (cur["rev_3_12"] > cfg.min_rev_3_12_ratio)
        & np.isfinite(cur["yoy_dec"])
        & (cur["yoy_dec"] >= cfg.min_rev_yoy)
    )
    if cfg.require_12m_high:
        cond = cond & cur["is_12m_high"]
    cur["rev_pass"] = cond
    return cur


def evaluate_price_and_rank(
    rev_passed_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    ohlcv_map: dict[str, pd.DataFrame],
    ref_market_date: pd.Timestamp,
    cfg: Strategy3AConfig = DEFAULT_CFG,
) -> pd.DataFrame:
    """純函式：對通過營收門檻的候選股計算價量均線、異常跳空防堵並完成 F2c 複合排序。"""
    meta_idx = meta_df.set_index("stock_id")
    rows: list[dict] = []

    for _, r in rev_passed_df.iterrows():
        sid = str(r["stock_id"])
        if sid not in meta_idx.index:
            continue
        m_row = meta_idx.loc[sid]
        tk = str(m_row["yf_ticker"])
        df = ohlcv_map.get(tk)
        if df is None or len(df) < 125:
            continue

        # 檢查最新交易日是否停牌落後大盤超過 3 天
        last_dt = pd.Timestamp(df["date"].iloc[-1])
        if (ref_market_date - last_dt).days > 4:
            continue

        c = df["close"].to_numpy(float)
        v = df["volume"].to_numpy(float)
        last_c = c[-1]
        last_v = v[-1]
        if not (np.isfinite(last_c) and last_c > 0 and np.isfinite(last_v) and last_v > 0):
            continue

        # 防資料斷層/減資異常跳空（近 65 交易日）
        ret1 = pd.Series(c).pct_change().to_numpy(float)
        tail_ret = ret1[-cfg.glitch_lookback_days :]
        if np.any(np.abs(tail_ret[np.isfinite(tail_ret)]) > cfg.glitch_ret_threshold):
            continue

        ma20 = float(np.mean(c[-20:]))
        ma60 = float(np.mean(c[-60:]))
        ma120 = float(np.mean(c[-120:]))
        vol20 = float(np.mean(v[-20:]))
        val20 = float(np.mean((c * v)[-20:]))
        ret60 = float(c[-1] / c[-61] - 1.0) if len(c) >= 61 and c[-61] > 0 else np.nan
        last_ret1 = float(ret1[-1]) if np.isfinite(ret1[-1]) else 0.0

        # 鎖定 6 條件過濾
        if vol20 < cfg.min_vol20_shares or val20 < cfg.min_val20_ntd:
            continue
        if not (last_c > ma20 and last_c > ma60 and last_c > ma120):
            continue
        if not np.isfinite(ret60):
            continue

        rows.append(
            {
                "stock_id": sid,
                "name": str(m_row["name"]) or str(r.get("mops_name", "")),
                "market": str(m_row["market"]).upper(),
                "yf_ticker": tk,
                "date": last_dt.strftime("%Y-%m-%d"),
                "close": round(last_c, 2),
                "ret1_pct": round(last_ret1 * 100.0, 2),
                "ret60_pct": round(ret60 * 100.0, 1),
                "yoy_pct": round(float(r["yoy_pct"]), 1),
                "mom_pct": round(float(r["mom_pct"]), 1) if np.isfinite(r["mom_pct"]) else np.nan,
                "rev_3_12": round(float(r["rev_3_12"]), 3),
                "vol20_lots": int(round(vol20 / 1000.0)),
                "val20_m": round(val20 / 1e6, 1),
                "limit_up_warn": last_ret1 >= 0.095,
            }
        )

    if not rows:
        return pd.DataFrame()

    res = pd.DataFrame(rows)
    # F2c 鎖定公式：rank_pct(rev_3_12) + rank_pct(ret60)
    res["rank_rev"] = res["rev_3_12"].rank(pct=True)
    res["rank_mom"] = res["ret60_pct"].rank(pct=True)
    res["score"] = (res["rank_rev"] + res["rank_mom"]).round(4)
    res = res.sort_values(["score", "rev_3_12"], ascending=[False, False]).reset_index(drop=True)
    res.insert(0, "rank", np.arange(1, len(res) + 1))
    return res


def run_live_scan(
    slots: int = DEFAULT_CFG.default_slots,
    held_stock_ids: list[str] | None = None,
    as_of: dt.date | None = None,
    allow_partial_rev: bool = False,
    cfg: Strategy3AConfig = DEFAULT_CFG,
) -> ScanResult:
    """執行完整即時掃描：抓全市場 MOPS 營收 → 預篩營收達標股 → 抓 Yahoo 日線 → 排序輸出 Top-N + 備補名單。"""
    today = as_of or dt.date.today()
    print("[1/3] 載入全上市櫃股票清單與公開資訊觀測站 (MOPS) 近 15 個月營收...")
    meta_df = fetch_stock_metadata()
    rev_df, latest_ym, warns = fetch_recent_mops_revenue(as_of=today, lookback_months=15, allow_partial=allow_partial_rev)

    rev_latest = compute_revenue_signals(rev_df, latest_ym, cfg=cfg)
    rev_passed = rev_latest[rev_latest["rev_pass"]].copy()

    # 只針對營收達標股 + 目前持股 + 0050.TW 抓近期日線（極速且防限流！）
    meta_map = dict(zip(meta_df["stock_id"], meta_df["yf_ticker"]))
    name_map = dict(zip(meta_df["stock_id"], meta_df["name"]))
    need_sids = set(rev_passed["stock_id"].astype(str).tolist())
    held_list = [str(s) for s in (held_stock_ids or [])]
    need_sids.update(held_list)

    tickers = [cfg.core_ticker] + [meta_map[s] for s in sorted(need_sids) if s in meta_map]
    print(f"[2/3] 營收達標 {len(rev_passed)} 檔（加計 0050 與既有持股共 {len(tickers)} 檔），抓取 Yahoo Finance 近 8 個月日線...")
    ohlcv_map = fetch_yf_ohlcv_batch(tickers, lookback_cal_days=260, end_date=today)

    core_df = ohlcv_map.get(cfg.core_ticker)
    if core_df is None or core_df.empty:
        raise RuntimeError(f"無法取得 {cfg.core_ticker} 最新報價，請檢查網路。")

    ref_date = pd.Timestamp(core_df["date"].iloc[-1])
    core_price = float(core_df["close"].iloc[-1])
    if (pd.Timestamp(today) - ref_date).days > 6:
        warns.append(f"0050 最新資料日期為 {ref_date.strftime('%Y-%m-%d')}，距離今天已超過 6 天，請確認是否為長假或行情延遲。")

    print("[3/3] 計算均線多頭、流動性、異常跳空防堵與 F2c 複合排序...")
    ranked = evaluate_price_and_rank(rev_passed, meta_df, ohlcv_map, ref_date, cfg=cfg)

    top_picks = ranked.head(slots).copy() if not ranked.empty else pd.DataFrame()
    backup_picks = ranked.iloc[slots : slots + cfg.backup_slots].copy() if len(ranked) > slots else pd.DataFrame()

    # 整理目前持股的最新報價（供換股與損益計算用）
    held_prices: dict[str, dict] = {}
    for sid in held_list:
        tk = meta_map.get(sid)
        df_h = ohlcv_map.get(tk) if tk else None
        if df_h is not None and not df_h.empty:
            c_arr = df_h["close"].to_numpy(float)
            v_arr = df_h["volume"].to_numpy(float)
            r1 = float(c_arr[-1] / c_arr[-2] - 1.0) if len(c_arr) >= 2 and c_arr[-2] > 0 else 0.0
            held_prices[sid] = {
                "name": name_map.get(sid, sid),
                "yf_ticker": tk,
                "date": pd.Timestamp(df_h["date"].iloc[-1]).strftime("%Y-%m-%d"),
                "close": round(float(c_arr[-1]), 2),
                "volume": float(v_arr[-1]),
                "ret1_pct": round(r1 * 100.0, 2),
                "limit_down_warn": r1 <= -0.095,
            }

    return ScanResult(
        scan_time=dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        market_date=ref_date.strftime("%Y-%m-%d"),
        rev_ym=latest_ym,
        total_meta_stocks=len(meta_df),
        rev_pass_count=len(rev_passed),
        final_pass_count=len(ranked),
        core_price=round(core_price, 2),
        core_date=ref_date.strftime("%Y-%m-%d"),
        top_picks=top_picks,
        backup_picks=backup_picks,
        all_passed=ranked,
        held_prices=held_prices,
        warnings=warns,
    )


def diff_actions(scan: ScanResult, current_holdings: dict[str, dict]) -> dict[str, list[dict]]:
    """比對目前持股與本月目標清單，產出「續抱（省稅）/ 賣出 / 新買進 / 備補」清單。"""
    top_ids = set(scan.top_picks["stock_id"].astype(str).tolist()) if not scan.top_picks.empty else set()
    held_ids = set(current_holdings.keys())

    keep_list, sell_list, buy_list, backup_list = [], [], [], []

    if not scan.top_picks.empty:
        for _, row in scan.top_picks.iterrows():
            d = row.to_dict()
            if d["stock_id"] in held_ids:
                keep_list.append(d)
            else:
                buy_list.append(d)

    for sid in sorted(held_ids - top_ids):
        info = current_holdings[sid]
        px_info = scan.held_prices.get(sid, {})
        sell_list.append(
            {
                "stock_id": sid,
                "name": info.get("name", px_info.get("name", sid)),
                "shares": info.get("shares", 0),
                "entry_price": info.get("entry_price", 0.0),
                "close": px_info.get("close", info.get("entry_price", 0.0)),
                "limit_down_warn": px_info.get("limit_down_warn", False),
            }
        )

    if not scan.backup_picks.empty:
        for _, row in scan.backup_picks.iterrows():
            backup_list.append(row.to_dict())

    return {"keep": keep_list, "sell": sell_list, "buy": buy_list, "backup": backup_list}
