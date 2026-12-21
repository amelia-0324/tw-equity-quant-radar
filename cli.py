"""
3A 選股雷達 ＋ 模擬盤記帳工具（主命令列程式）

常用指令：
  python cli.py scan                          # 掃描本月 F2c 目標清單（不改動模擬盤帳本）
  python cli.py init --capital 1000000        # 啟動全新模擬盤（50% 0050 + 50% F2c）
  python cli.py status                        # 查看模擬盤最新持股損益 & 對比 100% 0050 戰績
  python cli.py rebalance                     # 執行本月模擬盤換股（可加 --dry-run 先預覽）
  python cli.py annual-rebalance              # 每年 1 月執行核心 0050 / 衛星 F2c 調回 50/50
  python cli.py history                       # 查看歷史交易紀錄與淨值對比表
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys

import pandas as pd

from radar_3a.config import DEFAULT_CFG, NAV_HISTORY_FILE, TRADE_LOG_FILE
from radar_3a.paper_ledger import (
    execute_annual_rebalance,
    execute_monthly_rebalance,
    init_paper_portfolio,
    load_state,
    refresh_mark_to_market,
    save_scan_report_md,
)
from radar_3a.strategy_3a import ScanResult, diff_actions, run_live_scan


def _parse_skip(s: str | None) -> set[str]:
    if not s:
        return set()
    return {x.strip() for x in s.split(",") if x.strip()}


def _parse_overrides(s: str | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if not s:
        return out
    for part in s.split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def _print_scan(scan: ScanResult, state: dict | None) -> None:
    print("\n" + "=" * 96)
    print(f"  📡 路線 3A 選股雷達（50% 0050 + 50% F2c 月營收創高動能） | 行情日：{scan.market_date}")
    print("=" * 96)
    print(
        f"  採用月營收：{scan.rev_ym[0]}-{scan.rev_ym[1]:02d} | "
        f"全市場 {scan.total_meta_stocks} 檔 → 營收達標 {scan.rev_pass_count} 檔 → 均線/流動性全通過 {scan.final_pass_count} 檔"
    )
    print(f"  核心 0050.TW 最新收盤價：{scan.core_price:.2f} 元")

    for w in scan.warnings:
        print(f"  ⚠️  {w}")

    # 換股日曆提示
    today = dt.date.today()
    if today.day < DEFAULT_CFG.recommended_rebal_day:
        print(f"  💡 提示：建議換股日為每月 {DEFAULT_CFG.recommended_rebal_day} 日盤後（目前為 {today.month}/{today.day}，此清單供提前觀察）。")
    if state is not None:
        cur_yr = int(scan.market_date[:4])
        if today.month == 1 and cur_yr > int(state.get("last_annual_rebalance_year", cur_yr)):
            print("  ⚖️  【年度再平衡提醒】已進入新的一年 1 月！建議執行 `annual-rebalance` 將 0050 與 F2c 調回 50/50。")

    print("\n【🏆 本月目標持股清單（Top 排序）】")
    if scan.top_picks.empty:
        print("  ⚠️ 本月無任何股票通過嚴格條件（建議衛星部位暫時保留現金空手等待！）")
    else:
        print(f"  {'名次':>4s} {'代號':>6s} {'名稱':<10s} {'收盤':>8s} {'當日%':>7s} {'60日%':>8s} {'營收YoY':>9s} {'3/12月比':>8s} {'均量(張)':>8s} {'均額(M)':>8s}  備註")
        print("  " + "-" * 92)
        for _, r in scan.top_picks.iterrows():
            warn = "⚠️漲停注意" if r["limit_up_warn"] else ""
            print(
                f"  {int(r['rank']):4d} {r['stock_id']:>6s} {r['name']:<10s} {r['close']:8.2f} "
                f"{r['ret1_pct']:+6.2f}% {r['ret60_pct']:+7.1f}% {r['yoy_pct']:+8.1f}% "
                f"{r['rev_3_12']:8.2f} {int(r['vol20_lots']):8,d} {r['val20_m']:8.1f}  {warn}"
            )

    if not scan.backup_picks.empty:
        print("\n【🟡 備補清單（若目標股明早開盤漲停買不到，依序遞補）】")
        for _, r in scan.backup_picks.iterrows():
            print(
                f"  #{int(r['rank']):2d} {r['stock_id']} {r['name']:<10s} 收盤 {r['close']:7.2f} | "
                f"60日 {r['ret60_pct']:+6.1f}% | YoY {r['yoy_pct']:+6.1f}% | 3/12月比 {r['rev_3_12']:.2f}"
            )

    if state is not None:
        acts = diff_actions(scan, state["satellite"]["holdings"])
        print("\n【📋 與目前模擬盤比對：建議動作】")
        print("  ⚪ 續抱不動 (省0.3%稅)：", ", ".join(f"{x['stock_id']}{x['name']}" for x in acts["keep"]) or "無")
        print("  🔴 淘汰賣出           ：", ", ".join(
            f"{x['stock_id']}{x['name']}{' (⚠️跌停注意)' if x.get('limit_down_warn') else ''}" for x in acts["sell"]
        ) or "無")
        print("  🟢 新買進             ：", ", ".join(f"{x['stock_id']}{x['name']}" for x in acts["buy"]) or "無")


def _print_status(state: dict, snap: dict) -> None:
    print("\n" + "=" * 96)
    print(f"  📊 路線 3A 模擬盤即時戰績儀表板 | 估值日：{snap['date']}（起跑日：{state['start_date']}）")
    print("=" * 96)
    init_cap = float(state["initial_capital"])
    ex = snap["excess_pct"]
    badge = "🟢 領先 0050" if ex > 0 else ("🔴 落後 0050" if ex < 0 else "⚪ 平手")

    print(f"  起始本金     ：NT$ {init_cap:12,.0f}（衛星目標 {state['slots']} 檔｜單邊滑價設定 {state.get('slippage_rate', 0.0015)*100:.2f}%）")
    print(f"  3A 總資產    ：NT$ {snap['total_nav']:12,.0f} | 累積報酬：{snap['ret_3a_pct']:+6.2f}% | 最大回撤：{snap['mdd_3a_pct']:+6.2f}%")
    print(f"  100% 0050基準：NT$ {snap['bm_0050_nav']:12,.0f} | 累積報酬：{snap['ret_0050_pct']:+6.2f}% | 最大回撤：{snap['mdd_0050_pct']:+6.2f}%")
    print(f"  對戰結果     ：{badge} {ex:+.2f}%")
    print("-" * 96)
    print(
        f"  🏛️ 核心 0050：NT$ {snap['core_nav']:11,.0f}（佔比 {snap['core_weight_pct']:5.1f}%）"
        f"｜持股 {state['core']['shares']:,} 股 @ 現價 {state['core']['last_price']:.2f}｜現金 NT$ {state['core']['cash']:,.0f}"
    )
    print(
        f"  🚀 衛星 F2c ：NT$ {snap['sat_nav']:11,.0f}（佔比 {100-snap['core_weight_pct']:5.1f}%）"
        f"｜持股 {len(state['satellite']['holdings'])} 檔｜現金 NT$ {state['satellite']['cash']:,.0f}"
    )

    holdings = state["satellite"]["holdings"]
    if holdings:
        print("\n【衛星 F2c 目前持股明細】")
        print(f"  {'代號':>6s} {'名稱':<10s} {'買入日':>10s} {'股數':>8s} {'成本價':>8s} {'現價':>8s} {'市值(元)':>11s} {'未實現損益':>12s} {'報酬率':>8s}")
        print("  " + "-" * 90)
        for sid, h in sorted(holdings.items()):
            sh = int(h["shares"])
            ep = float(h["entry_price"])
            lp = float(h.get("last_price", ep))
            mv = sh * lp
            cost = float(h.get("entry_cost_total", sh * ep))
            pnl = mv - cost
            pct = (mv / cost - 1.0) * 100.0 if cost > 0 else 0.0
            print(
                f"  {sid:>6s} {h['name']:<10s} {h['entry_date']:>10s} {sh:8,d} {ep:8.2f} {lp:8.2f} "
                f"{mv:11,.0f} {pnl:+12,.0f} {pct:+7.2f}%"
            )

    if abs(snap["core_weight_pct"] - 50.0) >= 8.0:
        print(f"\n  💡 核心/衛星目前比例為 {snap['core_weight_pct']:.1f}% / {100-snap['core_weight_pct']:.1f}%（年底/明年 1 月可執行年度再平衡調回 50/50）。")


def cmd_scan(args) -> None:
    state = load_state()
    slots = args.slots or (int(state["slots"]) if state else DEFAULT_CFG.default_slots)
    held = list(state["satellite"]["holdings"].keys()) if state else []
    scan = run_live_scan(slots=slots, held_stock_ids=held, allow_partial_rev=args.allow_partial)
    _print_scan(scan, state)
    rpt = save_scan_report_md(scan, state)
    print(f"\n📝 戰報已存檔：{rpt}")


def cmd_init(args) -> None:
    if args.interactive:
        print("============================================================")
        print("  初始化全新 3A 模擬盤（50% 0050 + 50% F2c 月營收創高動能）")
        print("============================================================")
        cap_s = input("請輸入起始模擬本金（直接按 Enter 預設 1000000）: ").strip()
        if cap_s:
            args.capital = float(cap_s.replace(",", ""))
        sl_s = input("請輸入衛星持股檔數（建議 10 或 12 或 15，直接按 Enter 預設 10）: ").strip()
        if sl_s:
            args.slots = int(sl_s)
        if load_state() is not None:
            ans = input("偵測到已有模擬盤，確定要歸零重建嗎？(輸入 Y 確認，其他鍵取消): ").strip().upper()
            if ans != "Y":
                print("已取消，原模擬盤未變動。")
                return
            args.force = True
    existing = load_state()
    if existing is not None and not args.force:
        print("❌ 已經存在進行中的模擬盤（data/portfolio_state.json）！若要重新歸零開新局，請加上 --force。")
        sys.exit(1)
    scan = run_live_scan(slots=args.slots, allow_partial_rev=args.allow_partial)
    _print_scan(scan, None)
    state, rows = init_paper_portfolio(
        scan=scan,
        initial_capital=args.capital,
        slots=args.slots,
        slippage_rate=args.slippage,
        skip_ids=_parse_skip(args.skip),
        override_prices=_parse_overrides(args.override_price),
    )
    print(f"\n✅ 3A 模擬盤初始化完成！共記錄 {len(rows)} 筆初始建倉交易。")
    _, snap = refresh_mark_to_market(state, persist=False)
    _print_status(state, snap)


def cmd_rebalance(args) -> None:
    state = load_state()
    if state is None:
        print("❌ 尚未建立模擬盤！請先執行 `4_初始化新模擬盤.bat` 或啟動網頁儀表板初始化。")
        sys.exit(1)
    held = list(state["satellite"]["holdings"].keys())
    scan = run_live_scan(slots=int(state["slots"]), held_stock_ids=held, allow_partial_rev=args.allow_partial)
    _print_scan(scan, state)

    if args.interactive:
        _, dry_rows = execute_monthly_rebalance(
            state=state, scan=scan, dry_run=True, slippage_rate=args.slippage,
            skip_ids=_parse_skip(args.skip), override_prices=_parse_overrides(args.override_price),
        )
        print(f"\n【預覽試算 Dry-Run】預計執行 {len(dry_rows)} 筆交易：")
        for r in dry_rows:
            print(f"  [{r['action']:8s}] {r['stock_id']:>6s} {r['name']:<8s} {int(r['shares']):6,d}股 @ {r['exec_price']:7.2f} | 費稅 {r['fee_tax_ntd']:6,.0f}")
        ans = input("\n確認要正式寫入模擬盤帳本嗎？(輸入 Y 確認，其他鍵取消): ").strip().upper()
        if ans != "Y":
            print("已取消，帳本未變動。")
            return
        args.dry_run = False

    new_st, rows = execute_monthly_rebalance(
        state=state,
        scan=scan,
        dry_run=args.dry_run,
        slippage_rate=args.slippage,
        skip_ids=_parse_skip(args.skip),
        override_prices=_parse_overrides(args.override_price),
    )
    tag = "【預覽試算 Dry-Run（未寫入帳本）】" if args.dry_run else "【✅ 已正式寫入模擬盤帳本】"
    print(f"\n{tag} 共執行 {len(rows)} 筆紀錄：")
    for r in rows:
        print(
            f"  [{r['action']:8s}] {r['stock_id']:>6s} {r['name']:<8s} {int(r['shares']):6,d}股 @ {r['exec_price']:7.2f} "
            f"| 現金變動 {r['net_cash_delta']:+10,.0f} | 費稅 {r['fee_tax_ntd']:6,.0f} | 已實現 {r['realized_pnl']:+9,.0f}"
        )
    if not args.dry_run:
        save_scan_report_md(scan, new_st)
        _, snap = refresh_mark_to_market(new_st, persist=False)
        _print_status(new_st, snap)


def cmd_annual_rebalance(args) -> None:
    state = load_state()
    if state is None:
        print("❌ 尚未建立模擬盤！")
        sys.exit(1)
    new_st, rows, msg = execute_annual_rebalance(state, dry_run=args.dry_run)
    prefix = "【預覽試算 Dry-Run】" if args.dry_run else "✅ "
    print(f"\n{prefix}{msg}")
    for r in rows:
        print(f"  [{r['action']}] {r['stock_id']} {r['name']} {int(r['shares']):,}股 @ {r['exec_price']:.2f} | 費稅 {r['fee_tax_ntd']:,.0f}")


def cmd_status(args) -> None:
    state = load_state()
    if state is None:
        print("❌ 尚未建立模擬盤！請先執行 `4_初始化新模擬盤.bat` 或 `python cli.py init --capital 1000000`。")
        sys.exit(1)
    st, snap = refresh_mark_to_market(state, persist=not args.no_save)
    _print_status(st, snap)


def cmd_history(args) -> None:
    if NAV_HISTORY_FILE.exists():
        print("\n【📈 模擬盤歷史淨值對比 0050（最近 20 筆）】")
        df_nav = pd.read_csv(NAV_HISTORY_FILE)
        print(df_nav.tail(20).to_string(index=False))
    else:
        print("尚無淨值紀錄。")

    if TRADE_LOG_FILE.exists():
        print("\n【📒 最近 20 筆交易／除息紀錄】")
        df_tr = pd.read_csv(TRADE_LOG_FILE)
        cols = ["date", "account", "action", "stock_id", "name", "shares", "exec_price", "fee_tax_ntd", "realized_pnl", "note"]
        print(df_tr[cols].tail(20).to_string(index=False))
    else:
        print("尚無交易紀錄。")


def main() -> None:
    parser = argparse.ArgumentParser(description="路線 3A（50% 0050 + 50% F2c 月營收創高動能）選股雷達與模擬盤記帳工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan", help="掃描本月 F2c 選股清單（唯讀不改帳本）")
    p_scan.add_argument("--slots", type=int, default=None, help="目標持股檔數（預設 10，或延用模擬盤設定）")
    p_scan.add_argument("--allow-partial", action="store_true", help="允許使用尚未公告齊全的當月營收（不建議）")
    p_scan.set_defaults(func=cmd_scan)

    p_init = sub.add_parser("init", help="初始化全新 3A 模擬盤")
    p_init.add_argument("--capital", type=float, default=1_000_000.0, help="起始本金（台幣，預設 1,000,000）")
    p_init.add_argument("--slots", type=int, default=10, help="衛星持股檔數（預設 10，可設 10~15）")
    p_init.add_argument("--slippage", type=float, default=DEFAULT_CFG.stock_slippage_rate, help="個股單邊滑價率（預設 0.0015 即 0.15%）")
    p_init.add_argument("--skip", type=str, default=None, help="跳過無法買進之代號，逗號分隔（例如 2330,6187）")
    p_init.add_argument("--override-price", type=str, default=None, help="手動指定真實開盤價（例如 0050=62.5,6187=420）")
    p_init.add_argument("--allow-partial", action="store_true")
    p_init.add_argument("--force", action="store_true", help="覆蓋既有模擬盤重新開始")
    p_init.add_argument("--interactive", action="store_true", help="互動式輸入起始本金與檔數")
    p_init.set_defaults(func=cmd_init)

    p_reb = sub.add_parser("rebalance", help="執行每月 F2c 模擬盤換股")
    p_reb.add_argument("--dry-run", action="store_true", help="僅預覽試算，不寫入帳本")
    p_reb.add_argument("--interactive", action="store_true", help="先預覽再互動確認")
    p_reb.add_argument("--slippage", type=float, default=None, help="覆寫單邊滑價率")
    p_reb.add_argument("--skip", type=str, default=None, help="跳過明早漲停買不到之代號（自動由備補遞補）")
    p_reb.add_argument("--override-price", type=str, default=None, help="手動指定真實開盤成交價（如 2330=1050）")
    p_reb.add_argument("--allow-partial", action="store_true")
    p_reb.set_defaults(func=cmd_rebalance)

    p_ann = sub.add_parser("annual-rebalance", help="每年 1 月將核心 0050 與衛星 F2c 調回 50/50")
    p_ann.add_argument("--dry-run", action="store_true", help="僅預覽試算")
    p_ann.set_defaults(func=cmd_annual_rebalance)

    p_st = sub.add_parser("status", help="查看模擬盤最新持股損益與對比 0050 績效")
    p_st.add_argument("--no-save", action="store_true", help="只看不寫入 nav_history.csv")
    p_st.set_defaults(func=cmd_status)

    p_his = sub.add_parser("history", help="查看歷史淨值曲線與交易明細")
    p_his.set_defaults(func=cmd_history)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
