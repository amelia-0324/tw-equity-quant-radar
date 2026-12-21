"""
即時公開資料抓取器（零付費 API、自動快取、防中文路徑 SSL 錯誤）：
1. TWSE + TPEx 官方 OpenAPI：取得全市場最新上市櫃 4 碼普通股名單（含名稱、市場別、產業）。
2. 公開資訊觀測站 (mopsov.twse.com.tw)：增量抓取近 15 個完整月份全上市櫃月營收（單月永久快取，第二次執行僅抓最新 1 個月約 2 秒！）。
3. Yahoo Finance (yfinance)：只針對通過營收門檻的候選股 + 目前持股 + 0050.TW 抓近 260 日日線（約 10 秒完成，避免撞 429 限流）。
"""

from __future__ import annotations

import datetime as dt
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .config import (
    DATA_DIR,
    HTTP_HEADERS,
    META_CACHE_FILE,
    MOPS_CACHE_DIR,
    ensure_ascii_ca_bundle,
)

ensure_ascii_ca_bundle()

import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

_TR_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_TD_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")


def _clean_num(raw_html: str) -> float:
    txt = _TAG_RE.sub("", raw_html).replace(",", "").replace("&nbsp;", "").strip()
    if not txt or txt in ("-", "--", "－", "不適用"):
        return float("nan")
    try:
        return float(txt)
    except ValueError:
        return float("nan")


def parse_mops_revenue_html(html_text: str, year: int, month: int) -> list[dict]:
    """解析 MOPS 單月營收 HTML 彙總表，過濾出 4 碼一般上市櫃普通股（排除 ETF/DR）。"""
    rows: list[dict] = []
    for tr_m in _TR_RE.finditer(html_text):
        tds = _TD_RE.findall(tr_m.group(1))
        if len(tds) < 10:
            continue
        sid = _TAG_RE.sub("", tds[0]).strip()
        if not (len(sid) == 4 and sid.isdigit() and not sid.startswith("0") and not sid.startswith("91")):
            continue
        name = _TAG_RE.sub("", tds[1]).replace("&nbsp;", "").strip()
        rev_k = _clean_num(tds[2])
        mom_pct = _clean_num(tds[5])
        yoy_pct = _clean_num(tds[6])
        cum_yoy_pct = _clean_num(tds[9])
        if np.isnan(rev_k):
            continue
        rows.append(
            {
                "stock_id": sid,
                "mops_name": name,
                "year": year,
                "month": month,
                "revenue_k": rev_k,
                "mom_pct": mom_pct,
                "yoy_pct": yoy_pct,
                "cum_yoy_pct": cum_yoy_pct,
            }
        )
    return rows


def fetch_stock_metadata(max_cache_age_days: int = 7) -> pd.DataFrame:
    """從證交所與櫃買中心官方 OpenAPI 取得最新上市櫃 4 碼普通股清單（快取 7 天）。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if META_CACHE_FILE.exists():
        age_sec = time.time() - META_CACHE_FILE.stat().st_mtime
        if age_sec < max_cache_age_days * 86400:
            df_cached = pd.read_parquet(META_CACHE_FILE)
            if len(df_cached) > 1500:
                return df_cached

    sess = requests.Session()
    sess.headers.update(HTTP_HEADERS)
    rows: list[dict] = []

    # 1. 上市 TWSE
    try:
        r = sess.get("https://openapi.twse.com.tw/v1/opendata/t187ap03_L", timeout=20)
        if r.status_code == 200:
            for item in r.json():
                sid = str(item.get("公司代號", "")).strip()
                if len(sid) == 4 and sid.isdigit() and not sid.startswith("0") and not sid.startswith("91"):
                    rows.append(
                        {
                            "stock_id": sid,
                            "name": str(item.get("公司簡稱", item.get("公司名稱", ""))).strip(),
                            "market": "twse",
                            "yf_ticker": f"{sid}.TW",
                            "industry": str(item.get("產業別", "")).strip(),
                        }
                    )
    except Exception as e:
        print(f"[WARN] TWSE OpenAPI 讀取失敗：{e}")

    # 2. 上櫃 TPEx
    try:
        r = sess.get("https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O", timeout=20)
        if r.status_code == 200:
            for item in r.json():
                sid = str(item.get("SecuritiesCompanyCode", "")).strip()
                if len(sid) == 4 and sid.isdigit() and not sid.startswith("0") and not sid.startswith("91"):
                    rows.append(
                        {
                            "stock_id": sid,
                            "name": str(item.get("CompanyAbbreviation", item.get("CompanyName", ""))).strip(),
                            "market": "tpex",
                            "yf_ticker": f"{sid}.TWO",
                            "industry": str(item.get("SecuritiesIndustryCode", "")).strip(),
                        }
                    )
    except Exception as e:
        print(f"[WARN] TPEx OpenAPI 讀取失敗：{e}")

    if not rows:
        if META_CACHE_FILE.exists():
            return pd.read_parquet(META_CACHE_FILE)
        raise RuntimeError("無法取得 TWSE/TPEx 上市櫃名單，請檢查網路連線。")

    df = pd.DataFrame(rows).drop_duplicates(subset=["stock_id"], keep="first").sort_values("stock_id").reset_index(drop=True)
    df.to_parquet(META_CACHE_FILE, index=False)
    return df


def _prev_ym(year: int, month: int, step: int = 1) -> tuple[int, int]:
    total = year * 12 + (month - 1) - step
    return total // 12, total % 12 + 1


def _fetch_single_mops_month(year: int, month: int, force_refresh: bool = False) -> pd.DataFrame:
    MOPS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = MOPS_CACHE_DIR / f"rev_{year}_{month:02d}.parquet"
    if cache_path.exists() and not force_refresh:
        df_c = pd.read_parquet(cache_path)
        if len(df_c) >= 1400:
            return df_c

    roc = year - 1911
    sess = requests.Session()
    sess.headers.update(HTTP_HEADERS)
    rows: list[dict] = []
    for mkt in ("sii", "otc"):
        for ky in (0, 1):
            url = f"https://mopsov.twse.com.tw/nas/t21/{mkt}/t21sc03_{roc}_{month}_{ky}.html"
            for attempt in range(3):
                try:
                    r = sess.get(url, timeout=15)
                    if r.status_code == 404:
                        break
                    if r.status_code == 200 and len(r.content) > 500:
                        text = r.content.decode("big5", errors="ignore")
                        rows.extend(parse_mops_revenue_html(text, year, month))
                        break
                except Exception:
                    time.sleep(0.5 * (attempt + 1))
            time.sleep(0.08)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["stock_id", "year", "month"], keep="last").reset_index(drop=True)
        # 只有家數 >= 1400（已公告齊全）才永久寫入快取，避免把月初尚未公告完的半成品快取鎖死！
        if len(df) >= 1400:
            df.to_parquet(cache_path, index=False)
    return df


def fetch_recent_mops_revenue(
    as_of: dt.date | None = None,
    lookback_months: int = 15,
    allow_partial: bool = False,
) -> tuple[pd.DataFrame, tuple[int, int], list[str]]:
    """
    取得截至 as_of 為止，最近 lookback_months 個「完整公告月份」的全市場月營收表。
    回傳：(rev_df, (latest_year, latest_month), warnings_list)
    """
    today = as_of or dt.date.today()
    warns: list[str] = []

    cand_y, cand_m = _prev_ym(today.year, today.month, 1)
    if today.day < 11:
        warns.append(
            f"今天是 {today.isoformat()}（尚未過每月 10 日法定營收截止日），"
            f"{cand_y}-{cand_m:02d} 月營收可能尚未公告齊全！實戰建議等到每月 12~15 日盤後再換股。"
        )

    # 先確認最近一個候選月份的家數是否齊全
    df_latest = _fetch_single_mops_month(cand_y, cand_m, force_refresh=(today.day <= 16))
    if len(df_latest) < 1400 and not allow_partial:
        warns.append(
            f"{cand_y}-{cand_m:02d} 僅取得 {len(df_latest)} 家營收（未滿 1,400 家完整門檻），"
            f"自動改用前一個完整月份，避免資料不齊造成偏差。"
        )
        cand_y, cand_m = _prev_ym(cand_y, cand_m, 1)
        df_latest = _fetch_single_mops_month(cand_y, cand_m, force_refresh=False)

    if len(df_latest) < 500:
        raise RuntimeError(f"MOPS 無法取得 {cand_y}-{cand_m:02d} 月營收資料，請稍後再試。")

    target_yms = [_prev_ym(cand_y, cand_m, k) for k in range(1, lookback_months)]
    dfs = [df_latest]

    # 平行補抓其餘未快取的歷史月份
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_fetch_single_mops_month, y, m, False): (y, m) for y, m in target_yms}
        for fut in as_completed(futs):
            d_sub = fut.result()
            if not d_sub.empty:
                dfs.append(d_sub)

    rev_df = (
        pd.concat(dfs, ignore_index=True)
        .drop_duplicates(subset=["stock_id", "year", "month"], keep="last")
        .sort_values(["stock_id", "year", "month"])
        .reset_index(drop=True)
    )
    return rev_df, (cand_y, cand_m), warns


def fetch_yf_ohlcv_batch(
    tickers: list[str],
    lookback_cal_days: int = 260,
    end_date: dt.date | None = None,
) -> dict[str, pd.DataFrame]:
    """
    批次抓取指定股票清單的近期日線 OHLCV（auto_adjust=True，自動對應最新市價與還原均線）。
    回傳 {yf_ticker: DataFrame[date, open, high, low, close, volume]}。
    """
    uniq = sorted(set(tickers))
    if not uniq:
        return {}
    end_dt = (end_date or dt.date.today()) + dt.timedelta(days=2)
    start_dt = end_dt - dt.timedelta(days=lookback_cal_days)
    start_s = start_dt.strftime("%Y-%m-%d")
    end_s = end_dt.strftime("%Y-%m-%d")

    out: dict[str, pd.DataFrame] = {}
    batch_size = 70
    for i in range(0, len(uniq), batch_size):
        sub = uniq[i : i + batch_size]
        for attempt in range(2):
            try:
                raw = yf.download(
                    sub,
                    start=start_s,
                    end=end_s,
                    auto_adjust=True,
                    group_by="ticker",
                    progress=False,
                    threads=True,
                )
                if raw is None or raw.empty:
                    break
                if len(sub) == 1:
                    tk = sub[0]
                    ds = raw[tk] if isinstance(raw.columns, pd.MultiIndex) else raw
                    cleaned = _clean_ohlcv_df(ds)
                    if cleaned is not None:
                        out[tk] = cleaned
                else:
                    top_cols = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()
                    for tk in sub:
                        if tk not in top_cols:
                            continue
                        cleaned = _clean_ohlcv_df(raw[tk])
                        if cleaned is not None:
                            out[tk] = cleaned
                break
            except Exception as e:
                if attempt == 1:
                    print(f"[WARN] Yahoo Finance 批次抓取異常 ({sub[0]}..): {e}")
                time.sleep(1.5)
        if i + batch_size < len(uniq):
            time.sleep(0.4)
    return out


def _clean_ohlcv_df(ds: pd.DataFrame) -> pd.DataFrame | None:
    if ds is None or ds.empty:
        return None
    df = ds.reset_index().rename(
        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
    )
    req = ["date", "open", "high", "low", "close", "volume"]
    if not all(c in df.columns for c in req):
        return None
    df = df[req].dropna(subset=["open", "high", "low", "close"]).copy()
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).astype("datetime64[ns]")
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["close"]).sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    return df if not df.empty else None
