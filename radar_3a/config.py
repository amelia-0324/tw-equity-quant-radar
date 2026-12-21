"""
3A 策略鎖定參數與環境設定（規則已鎖死，嚴禁事後看後照鏡偷改參數！）

策略定義（路線 3A）：
- 核心帳戶 (50%)：死抱含息 0050.TW
- 衛星帳戶 (50%)：F2c 月營收創高 + 動能（預設 10 檔；可於初始化時指定 10~15 檔）
  1. 流動性：近 20 日均量 >= 500 張 且 均成交金額 >= 2,000 萬台幣
  2. 多頭趨勢：最新收盤價同時站上 MA20、MA60、MA120
  3. 乾淨價量：近 65 交易日無單日超過 ±10.5% 異常跳空，且當日成交量 > 0
  4. 月營收創高：最新已公告完整月份之月營收創近 12 個月新高（>= 99.9% 最高值）
  5. 營收成長動能：月營收 YoY >= +15% 且 近 3 月平均營收 / 近 12 月平均營收 > 1.0
  6. 排名公式：rank_pct(近3月/近12月均營收) + rank_pct(近60日報酬率)，由高到低取前 N 檔
- 換股頻率：每月 15 日後第一個交易日盤後掃描、隔日開盤換股（避開週末與春節順延公告空窗）
- 年度再平衡：每年 1 月首次換股時，將核心 0050 與衛星 F2c 調回 50% / 50%
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import certifi

# 修正 Windows 使用者目錄或專案路徑含非 ASCII 字元時，導致 curl_cffi SSL 憑證讀取失敗的問題
def ensure_ascii_ca_bundle() -> str:
    ca_ascii = Path(tempfile.gettempdir()) / "cacert_ascii.pem"
    if not ca_ascii.exists():
        shutil.copy2(certifi.where(), ca_ascii)
    os.environ["CURL_CA_BUNDLE"] = str(ca_ascii)
    os.environ["SSL_CERT_FILE"] = str(ca_ascii)
    return str(ca_ascii)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MOPS_CACHE_DIR = DATA_DIR / "mops_rev_cache"
REPORTS_DIR = PROJECT_ROOT / "reports"
STATE_FILE = DATA_DIR / "portfolio_state.json"
TRADE_LOG_FILE = DATA_DIR / "trade_log.csv"
NAV_HISTORY_FILE = DATA_DIR / "nav_history.csv"
META_CACHE_FILE = DATA_DIR / "tw_stock_meta.parquet"

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}


@dataclass(frozen=True)
class Strategy3AConfig:
    core_ticker: str = "0050.TW"
    core_weight: float = 0.50
    sat_weight: float = 0.50

    # F2c 鎖定門檻（與 2019–2026 回測 100% 一致）
    default_slots: int = 10
    backup_slots: int = 5
    min_vol20_shares: int = 500_000       # 500 張
    min_val20_ntd: float = 20_000_000.0   # 2,000 萬台幣
    min_rev_yoy: float = 0.15             # +15%
    min_rev_3_12_ratio: float = 1.0       # 近 3 月均 > 近 12 月均
    require_12m_high: bool = True
    glitch_lookback_days: int = 65
    glitch_ret_threshold: float = 0.105

    # 嚴苛實戰摩擦成本（與零灌水回測 0.885% 一致）
    stock_fee_rate: float = 0.001425
    stock_tax_rate: float = 0.0030
    stock_slippage_rate: float = 0.0015   # 單邊滑價 0.15%（可由 CLI 覆寫）
    etf_fee_rate: float = 0.001425
    etf_tax_rate: float = 0.0010
    min_fee_ntd: float = 20.0

    # 建議換股日（每月 >= 15 日盤後，100% 避開春節/連假營收順延）
    recommended_rebal_day: int = 15


DEFAULT_CFG = Strategy3AConfig()
