"""
路線 3A 選股雷達 ＋ 模擬盤互動式網頁儀表板後端（FastAPI + Uvicorn）
啟動方式：雙擊 0_啟動3A網頁儀表板.bat 或執行 python dashboard_server.py --open-browser
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import subprocess
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from radar_3a.auto_runner import (
    load_auto_status,
    load_pending_orders,
    run_daily_automation,
)
from radar_3a.config import (
    DATA_DIR,
    DEFAULT_CFG,
    NAV_HISTORY_FILE,
    PROJECT_ROOT,
    TRADE_LOG_FILE,
)
from radar_3a.paper_ledger import (
    _compute_nav_dict,
    execute_annual_rebalance,
    execute_monthly_rebalance,
    init_paper_portfolio,
    load_state,
    refresh_mark_to_market,
    save_scan_report_md,
)
from radar_3a.strategy_3a import ScanResult, diff_actions, run_live_scan

STATIC_DIR = PROJECT_ROOT / "static"
LAST_SCAN_CACHE = DATA_DIR / "last_scan_cache.json"

# 已驗證之 2019H2–2026 零灌水歷史基準參考（提醒投資人策略脾氣與正常波動區間）
VERIFIED_BACKTEST_REF = {
    "period": "2019/07 ～ 2026/11（8 個年度｜扣 0.885% 重滑價稅費｜零未來函數）",
    "summary": {
        "cagr_3a": 40.2,
        "cagr_0050": 27.5,
        "mdd_3a": -32.2,
        "mdd_0050": -33.8,
        "sharpe_3a": 1.39,
        "sharpe_0050": 1.23,
        "beat_prob_pct": 92.9,
    },
    "yearly": [
        {"year": "2019H2", "ret_0050": 18.3, "ret_f2c": 9.7, "ret_3a": 14.0, "diff": -4.3},
        {"year": "2020", "ret_0050": 30.2, "ret_f2c": 156.4, "ret_3a": 93.3, "diff": 63.1},
        {"year": "2021", "ret_0050": 19.9, "ret_f2c": 103.6, "ret_3a": 61.7, "diff": 41.8},
        {"year": "2022", "ret_0050": -21.7, "ret_f2c": -26.4, "ret_3a": -24.0, "diff": -2.3},
        {"year": "2023", "ret_0050": 26.9, "ret_f2c": 54.1, "ret_3a": 40.5, "diff": 13.6},
        {"year": "2024", "ret_0050": 49.3, "ret_f2c": 93.8, "ret_3a": 71.5, "diff": 22.2},
        {"year": "2025", "ret_0050": 38.1, "ret_f2c": -2.2, "ret_3a": 17.9, "diff": -20.2},
        {"year": "2026", "ret_0050": 51.9, "ret_f2c": 42.6, "ret_3a": 47.3, "diff": -4.6},
    ],
    "crashes": [
        {"name": "2020 疫情股災 (01-03)", "ret_0050": -19.5, "mdd_0050": -28.2, "ret_3a": -15.0, "mdd_3a": -23.6},
        {"name": "2022 升息熊市 (01-10)", "ret_0050": -29.6, "mdd_0050": -33.8, "ret_3a": -28.3, "mdd_3a": -31.6},
        {"name": "2025 關稅股災 (02-04)", "ret_0050": -12.5, "mdd_0050": -26.4, "ret_3a": -12.1, "mdd_3a": -32.2},
    ],
}

app = FastAPI(title="路線 3A 量化選股與模擬盤儀表板", version="1.0.0")
_LOCK = threading.Lock()


def _sanitize_json(obj: Any) -> Any:
    """確保所有 NaN/Inf 轉為 None，避免 JSON 序列化報錯。"""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(x) for x in obj]
    return obj


def _scan_to_dict(scan: ScanResult) -> dict[str, Any]:
    return _sanitize_json(
        {
            "scan_time": scan.scan_time,
            "market_date": scan.market_date,
            "rev_ym": list(scan.rev_ym),
            "rev_ym_label": f"{scan.rev_ym[0]}-{scan.rev_ym[1]:02d}",
            "total_meta_stocks": int(scan.total_meta_stocks),
            "rev_pass_count": int(scan.rev_pass_count),
            "final_pass_count": int(scan.final_pass_count),
            "core_price": float(scan.core_price),
            "core_date": scan.core_date,
            "top_picks": scan.top_picks.to_dict(orient="records") if not scan.top_picks.empty else [],
            "backup_picks": scan.backup_picks.to_dict(orient="records") if not scan.backup_picks.empty else [],
            "all_passed": scan.all_passed.to_dict(orient="records") if not scan.all_passed.empty else [],
            "held_prices": scan.held_prices,
            "warnings": scan.warnings,
        }
    )


def _dict_to_scan(d: dict[str, Any]) -> ScanResult:
    return ScanResult(
        scan_time=d["scan_time"],
        market_date=d["market_date"],
        rev_ym=(int(d["rev_ym"][0]), int(d["rev_ym"][1])),
        total_meta_stocks=int(d["total_meta_stocks"]),
        rev_pass_count=int(d["rev_pass_count"]),
        final_pass_count=int(d["final_pass_count"]),
        core_price=float(d["core_price"]),
        core_date=d["core_date"],
        top_picks=pd.DataFrame(d.get("top_picks", [])),
        backup_picks=pd.DataFrame(d.get("backup_picks", [])),
        all_passed=pd.DataFrame(d.get("all_passed", [])),
        held_prices=d.get("held_prices", {}),
        warnings=d.get("warnings", []),
    )


def _save_last_scan(scan: ScanResult) -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data = _scan_to_dict(scan)
    LAST_SCAN_CACHE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def _load_last_scan_dict() -> dict[str, Any] | None:
    if not LAST_SCAN_CACHE.exists():
        return None
    try:
        return json.loads(LAST_SCAN_CACHE.read_text(encoding="utf-8"))
    except Exception:
        return None


def _query_windows_scheduler(task_name: str = "3A_PaperTrader_Daily") -> dict[str, Any]:
    """查詢 Windows 工作排程器是否已啟用每日自動任務（快速非阻塞）。"""
    try:
        ps = (
            f"$t = Get-ScheduledTask -TaskName '{task_name}' -ErrorAction SilentlyContinue; "
            f"if (-not $t) {{ '{{\"installed\":false}}' }} else {{ "
            f"$i = Get-ScheduledTaskInfo -TaskName '{task_name}'; "
            f"@{{installed=$true; state=$t.State.ToString(); "
            f"next_run=($i.NextRunTime.ToString('yyyy-MM-dd HH:mm')); "
            f"last_run=if($i.LastRunTime.Year -gt 2000){{$i.LastRunTime.ToString('yyyy-MM-dd HH:mm')}}else{{''}}}} | ConvertTo-Json -Compress }}"
        )
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True, text=True, timeout=4, encoding="utf-8", errors="replace",
        )
        if r.returncode == 0 and r.stdout.strip():
            return json.loads(r.stdout.strip())
    except Exception:
        pass
    return {"installed": False, "state": "Unknown", "next_run": "", "last_run": ""}


def _build_overview_payload() -> dict[str, Any]:
    state = load_state()
    last_scan_dict = _load_last_scan_dict()

    nav_rows: list[dict[str, Any]] = []
    if NAV_HISTORY_FILE.exists():
        df_nav = pd.read_csv(NAV_HISTORY_FILE, dtype={"date": str})
        nav_rows = _sanitize_json(df_nav.to_dict(orient="records"))

    trade_rows: list[dict[str, Any]] = []
    if TRADE_LOG_FILE.exists():
        df_tr = pd.read_csv(TRADE_LOG_FILE, dtype={"date": str, "stock_id": str})
        trade_rows = _sanitize_json(df_tr.iloc[::-1].to_dict(orient="records"))

    snapshot = None
    holdings_view: list[dict[str, Any]] = []
    allocation_slices: list[dict[str, Any]] = []
    annual_rebal_due = False
    actions = None

    if state is not None:
        as_of = nav_rows[-1]["date"] if nav_rows else state["start_date"]
        snapshot = _compute_nav_dict(state, as_of)
        if nav_rows:
            snapshot["mdd_3a_pct"] = float(nav_rows[-1].get("mdd_3a_pct", 0.0))
            snapshot["mdd_0050_pct"] = float(nav_rows[-1].get("mdd_0050_pct", 0.0))

        total_nav = max(float(snapshot["total_nav"]), 1.0)
        core_mv = int(state["core"]["shares"]) * float(state["core"]["last_price"])
        allocation_slices.append({"label": "0050 核心持股", "value": round(core_mv, 0), "group": "core"})

        for sid, h in sorted(state["satellite"]["holdings"].items()):
            sh = int(h["shares"])
            ep = float(h["entry_price"])
            lp = float(h.get("last_price", ep))
            mv = sh * lp
            cost = float(h.get("entry_cost_total", sh * ep))
            pnl = mv - cost
            pct = (mv / cost - 1.0) * 100.0 if cost > 0 else 0.0
            holdings_view.append(
                {
                    "stock_id": sid,
                    "name": h.get("name", sid),
                    "entry_date": h.get("entry_date", ""),
                    "shares": sh,
                    "entry_price": round(ep, 2),
                    "last_price": round(lp, 2),
                    "market_value": round(mv, 0),
                    "cost_total": round(cost, 0),
                    "unrealized_pnl": round(pnl, 0),
                    "ret_pct": round(pct, 2),
                    "weight_pct": round(mv / total_nav * 100.0, 2),
                }
            )
            allocation_slices.append({"label": f"{sid} {h.get('name', '')}", "value": round(mv, 0), "group": "sat"})

        holdings_view.sort(key=lambda x: x["ret_pct"], reverse=True)
        total_cash = float(state["core"]["cash"]) + float(state["satellite"]["cash"])
        if total_cash > 100:
            allocation_slices.append({"label": "現金部位", "value": round(total_cash, 0), "group": "cash"})

        today = dt.date.today()
        last_ann = int(state.get("last_annual_rebalance_year", today.year))
        if (today.month == 1 and today.year > last_ann) or abs(snapshot["core_weight_pct"] - 50.0) >= 8.0:
            annual_rebal_due = True

        if last_scan_dict is not None:
            scan_obj = _dict_to_scan(last_scan_dict)
            slots = int(state.get("slots", DEFAULT_CFG.default_slots))
            if not scan_obj.all_passed.empty:
                scan_obj.top_picks = scan_obj.all_passed.head(slots).copy()
                scan_obj.backup_picks = scan_obj.all_passed.iloc[slots : slots + DEFAULT_CFG.backup_slots].copy()
            actions = _sanitize_json(diff_actions(scan_obj, state["satellite"]["holdings"]))

    today_d = dt.date.today()
    rebal_reminder = (
        f"每月 {DEFAULT_CFG.recommended_rebal_day} 日盤後為建議換股日（今天 {today_d.month}/{today_d.day}"
        + ("，本月已達建議換股窗口 ✅" if today_d.day >= DEFAULT_CFG.recommended_rebal_day else "，可先觀察名單 👀")
        + "）"
    )

    return _sanitize_json(
        {
            "has_portfolio": state is not None,
            "state": state,
            "snapshot": snapshot,
            "holdings": holdings_view,
            "allocation": allocation_slices,
            "nav_history": nav_rows,
            "trade_log": trade_rows,
            "last_scan": last_scan_dict,
            "actions": actions,
            "annual_rebal_due": annual_rebal_due,
            "rebal_reminder": rebal_reminder,
            "auto_status": load_auto_status(),
            "pending_orders": load_pending_orders(),
            "scheduler": _query_windows_scheduler(),
            "backtest_ref": VERIFIED_BACKTEST_REF,
            "server_time": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    )


class ScanRequest(BaseModel):
    slots: int | None = Field(default=None, ge=5, le=25)
    allow_partial: bool = False


class InitRequest(BaseModel):
    capital: float = Field(default=1_000_000.0, ge=50_000.0, le=500_000_000.0)
    slots: int = Field(default=10, ge=5, le=20)
    slippage_rate: float = Field(default=0.0015, ge=0.0, le=0.02)
    skip_ids: list[str] = Field(default_factory=list)
    override_prices: dict[str, float] = Field(default_factory=dict)
    force: bool = True
    reuse_scan: bool = True


class RebalanceRequest(BaseModel):
    dry_run: bool = True
    skip_ids: list[str] = Field(default_factory=list)
    override_prices: dict[str, float] = Field(default_factory=dict)
    slippage_rate: float | None = Field(default=None, ge=0.0, le=0.02)


class AnnualRebalanceRequest(BaseModel):
    dry_run: bool = True


@app.get("/", response_class=HTMLResponse)
def index_page():
    html_file = STATIC_DIR / "index.html"
    if not html_file.exists():
        raise HTTPException(status_code=404, detail="找不到 static/index.html")
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.get("/api/overview")
def api_overview():
    return _build_overview_payload()


@app.post("/api/refresh")
def api_refresh():
    with _LOCK:
        state = load_state()
        if state is None:
            raise HTTPException(status_code=400, detail="尚未建立模擬盤，請先初始化。")
        refresh_mark_to_market(state, persist=True)
        return _build_overview_payload()


@app.post("/api/auto-run")
def api_auto_run():
    with _LOCK:
        res = run_daily_automation(auto_init_if_missing=False)
        payload = _build_overview_payload()
        payload["auto_run_result"] = _sanitize_json(res)
        return payload


@app.post("/api/scan")
def api_scan(req: ScanRequest):
    with _LOCK:
        state = load_state()
        slots = req.slots or (int(state["slots"]) if state else DEFAULT_CFG.default_slots)
        held = list(state["satellite"]["holdings"].keys()) if state else []
        scan = run_live_scan(slots=slots, held_stock_ids=held, allow_partial_rev=req.allow_partial)
        _save_last_scan(scan)
        save_scan_report_md(scan, state)
        return _build_overview_payload()


@app.post("/api/init")
def api_init(req: InitRequest):
    with _LOCK:
        existing = load_state()
        if existing is not None and not req.force:
            raise HTTPException(status_code=400, detail="已存在模擬盤，若要重建請勾選強制重建。")

        scan_obj = None
        if req.reuse_scan:
            cached = _load_last_scan_dict()
            if cached is not None:
                try:
                    t_scan = dt.datetime.strptime(cached["scan_time"], "%Y-%m-%d %H:%M:%S")
                    if (dt.datetime.now() - t_scan).total_seconds() < 7200 and cached.get("all_passed"):
                        scan_obj = _dict_to_scan(cached)
                        scan_obj.top_picks = scan_obj.all_passed.head(req.slots).copy()
                        scan_obj.backup_picks = scan_obj.all_passed.iloc[req.slots : req.slots + DEFAULT_CFG.backup_slots].copy()
                except Exception:
                    scan_obj = None

        if scan_obj is None:
            scan_obj = run_live_scan(slots=req.slots)
            _save_last_scan(scan_obj)

        state, rows = init_paper_portfolio(
            scan=scan_obj,
            initial_capital=req.capital,
            slots=req.slots,
            slippage_rate=req.slippage_rate,
            skip_ids=set(req.skip_ids),
            override_prices=req.override_prices,
        )
        save_scan_report_md(scan_obj, state)
        payload = _build_overview_payload()
        payload["executed_trades"] = _sanitize_json(rows)
        return payload


@app.post("/api/rebalance")
def api_rebalance(req: RebalanceRequest):
    with _LOCK:
        state = load_state()
        if state is None:
            raise HTTPException(status_code=400, detail="尚未建立模擬盤，請先初始化。")
        cached = _load_last_scan_dict()
        held = list(state["satellite"]["holdings"].keys())
        slots = int(state.get("slots", DEFAULT_CFG.default_slots))

        # 若無快取或快取缺現有持股報價，自動重掃最新資料
        scan_obj = None
        if cached is not None:
            try:
                t_scan = dt.datetime.strptime(cached["scan_time"], "%Y-%m-%d %H:%M:%S")
                has_all_held = all(s in cached.get("held_prices", {}) for s in held)
                if (dt.datetime.now() - t_scan).total_seconds() < 7200 and has_all_held:
                    scan_obj = _dict_to_scan(cached)
                    scan_obj.top_picks = scan_obj.all_passed.head(slots).copy()
                    scan_obj.backup_picks = scan_obj.all_passed.iloc[slots : slots + DEFAULT_CFG.backup_slots].copy()
            except Exception:
                scan_obj = None

        if scan_obj is None:
            scan_obj = run_live_scan(slots=slots, held_stock_ids=held)
            _save_last_scan(scan_obj)

        new_st, rows = execute_monthly_rebalance(
            state=state,
            scan=scan_obj,
            dry_run=req.dry_run,
            slippage_rate=req.slippage_rate,
            skip_ids=set(req.skip_ids),
            override_prices=req.override_prices,
        )
        if not req.dry_run:
            save_scan_report_md(scan_obj, new_st)
        payload = _build_overview_payload() if not req.dry_run else {}
        return _sanitize_json(
            {
                "dry_run": req.dry_run,
                "trades": rows,
                "overview": payload if not req.dry_run else None,
            }
        )


@app.post("/api/annual-rebalance")
def api_annual_rebalance(req: AnnualRebalanceRequest):
    with _LOCK:
        state = load_state()
        if state is None:
            raise HTTPException(status_code=400, detail="尚未建立模擬盤。")
        _, rows, msg = execute_annual_rebalance(state, dry_run=req.dry_run)
        return _sanitize_json(
            {
                "dry_run": req.dry_run,
                "message": msg,
                "trades": rows,
                "overview": _build_overview_payload() if not req.dry_run else None,
            }
        )


@app.get("/api/export/trades.csv")
def api_export_trades():
    if not TRADE_LOG_FILE.exists():
        raise HTTPException(status_code=404, detail="尚無交易紀錄")
    return FileResponse(TRADE_LOG_FILE, filename="3a_trade_log.csv", media_type="text/csv")


@app.get("/api/export/nav.csv")
def api_export_nav():
    if not NAV_HISTORY_FILE.exists():
        raise HTTPException(status_code=404, detail="尚無淨值紀錄")
    return FileResponse(NAV_HISTORY_FILE, filename="3a_nav_history.csv", media_type="text/csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="啟動路線 3A 互動式網頁儀表板")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8530)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print("=" * 72)
    print(f"  🚀 路線 3A 量化選股雷達與模擬盤儀表板已啟動：{url}")
    print("  （保持此視窗開啟即可使用網頁介面；關閉視窗即停止本機服務）")
    print("=" * 72)

    if args.open_browser:
        def _open():
            time.sleep(1.2)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
