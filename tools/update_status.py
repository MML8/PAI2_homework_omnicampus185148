#!/usr/bin/env python
"""status/status.json を唯一の進捗データ源として、PROGRESS.md と status/dashboard.html を再生成する。

使い方（どれも実行後に PROGRESS.md / dashboard.html を再生成する）:
  python tools/update_status.py                       # 再生成のみ
  python tools/update_status.py current "いまやっていること"
  python tools/update_status.py phase P1 doing        # todo/doing/done/blocked/skipped（開始・終了時刻と実績時間は自動記録）
  python tools/update_status.py phase P1 done --artifact outputs/videos/ep000.mp4
  python tools/update_status.py hyp H-A 成立 --evidence "成功率 62%..." --figure outputs/figures/x.png
  python tools/update_status.py system logger 動作確認済み
  python tools/update_status.py decision "判断の内容"
  python tools/update_status.py issue "未解決課題"
  python tools/update_status.py resolve 1             # issues の番号（1始まり）を解決済みにする
  python tools/update_status.py run --label P3本番 --done 12 --total 300 --successes 8 --sec 41.2

他スクリプトからは `from tools.update_status import update_run` 等で呼べる（標準ライブラリのみ使用）。
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "status" / "status.json"
PROGRESS_MD = ROOT / "PROGRESS.md"
DASHBOARD = ROOT / "status" / "dashboard.html"

PHASE_STATES = ["todo", "doing", "done", "blocked", "skipped"]
HYP_STATES = ["未検証", "検証中", "成立", "部分成立", "不成立"]
SYS_STATES = ["未着手", "実装中", "動作確認済み"]

ICON = {
    # phases
    "todo": "⬜", "doing": "🔄", "done": "✅", "blocked": "⚠️", "skipped": "⏭",
    # hypotheses
    "未検証": "⬜", "検証中": "🔄", "成立": "✅", "部分成立": "🟡", "不成立": "❌",
    # system
    "未着手": "⬜", "実装中": "🔄", "動作確認済み": "✅",
}
# dashboard の色（背景）
COLOR = {
    "todo": "#eceff1", "doing": "#fff3cd", "done": "#d4edda", "blocked": "#f8d7da", "skipped": "#e2e3e5",
    "未検証": "#eceff1", "検証中": "#fff3cd", "成立": "#d4edda", "部分成立": "#fde9c8", "不成立": "#f8d7da",
    "未着手": "#eceff1", "実装中": "#fff3cd", "動作確認済み": "#d4edda",
}


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def _retry(fn, tries: int = 50, wait: float = 0.1):
    """Windows では別プロセスが開いている間の置換・読み込みが失敗する（WinError 32）ため、少し待って再試行する。"""
    import time
    for k in range(tries):
        try:
            return fn()
        except (PermissionError, json.JSONDecodeError):
            if k == tries - 1:
                raise
            time.sleep(wait)


def load() -> dict:
    def _load():
        with open(STATUS, encoding="utf-8") as f:
            return json.load(f)
    return _retry(_load)


def save(s: dict) -> None:
    s["updated_at"] = now()
    tmp = STATUS.with_suffix(f".json.{os.getpid()}.tmp")  # 並行実行時に一時ファイルが衝突しないようプロセスごとに分ける
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=2)
    _retry(lambda: os.replace(tmp, STATUS))  # 書き込み途中で読まれても壊れないよう原子的に置換
    _retry(lambda: render(s))


def _hours(a: str | None, b: str | None) -> float | None:
    if not a or not b:
        return None
    return round((datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds() / 3600, 2)


# ---------------------------------------------------------------- 更新API
def set_current(text: str) -> None:
    s = load()
    s["current"] = {"text": text, "started_at": now()}
    save(s)


def set_phase(pid: str, status: str, artifacts: list[str] | None = None) -> None:
    assert status in PHASE_STATES, status
    s = load()
    p = next(p for p in s["phases"] if p["id"] == pid)
    p["status"] = status
    if status == "doing" and not p.get("started_at"):
        p["started_at"] = now()
    if status in ("done", "skipped"):
        p["finished_at"] = now()
        p["actual_h"] = _hours(p.get("started_at"), p["finished_at"])
    for a in artifacts or []:
        if a not in p["artifacts"]:
            p["artifacts"].append(a)
    save(s)


def set_hypothesis(hid: str, status: str, evidence: str | None = None, figure: str | None = None) -> None:
    assert status in HYP_STATES, status
    s = load()
    h = next(h for h in s["hypotheses"] if h["id"] == hid)
    h["status"] = status
    if evidence is not None:
        h["evidence"] = evidence
    if figure is not None:
        h["figure"] = figure
    save(s)


def set_system(cid: str, status: str) -> None:
    assert status in SYS_STATES, status
    s = load()
    next(c for c in s["system"] if c["id"] == cid)["status"] = status
    save(s)


def add_decision(text: str) -> None:
    s = load()
    s["decisions"].append({"at": now(), "text": text})
    save(s)


def add_issue(text: str) -> None:
    s = load()
    s["issues"].append({"at": now(), "text": text, "resolved_at": None})
    save(s)


def resolve_issue(n: int) -> None:
    s = load()
    s["issues"][n - 1]["resolved_at"] = now()
    save(s)


def update_run(done: int, total: int, successes: int, sec_per_episode: float | None, label: str | None = None) -> None:
    """バッチ実行の進捗。1エピソードごとに呼ぶ。"""
    s = load()
    r = s["run"]
    if label is not None:
        r["label"] = label
    r.update(done=done, total=total, successes=successes)
    r["success_rate"] = round(successes / done, 4) if done else None
    r["sec_per_episode"] = round(sec_per_episode, 2) if sec_per_episode else None
    if sec_per_episode and total > done:
        r["eta"] = (datetime.now() + timedelta(seconds=sec_per_episode * (total - done))).replace(microsecond=0).isoformat()
    else:
        r["eta"] = None
    r["updated_at"] = now()
    save(s)


# ---------------------------------------------------------------- 描画
def _fmt_t(t: str | None) -> str:
    return t.replace("T", " ")[5:16] if t else "-"


def _mermaid(s: dict) -> str:
    st = {c["id"]: c["status"] for c in s["system"]}
    cls = {"未着手": "todo", "実装中": "doing", "動作確認済み": "done"}
    lines = [
        "```mermaid",
        "flowchart LR",
        "  sim[gym-aloha<br/>MuJoCo] -->|obs| policy[ACT方策<br/>推論]",
        "  policy -->|action| sim",
        "  sim -->|physics data| logger[ロガー<br/>接触力・関節角・報酬段階]",
        "  logger --> data[(episodes/*.npz<br/>+ 動画)]",
        "  harness[評価ハーネス] -.-> sim",
        "  data --> metrics[指標集計 H-A]",
        "  data --> classify[失敗分類 H-B]",
        "  data --> predict[失敗予測器 H-C/H-D]",
        "  metrics & classify & predict --> report[レポート・動画]",
        "  logger & metrics & classify & predict -.-> progress[status.json<br/>→ PROGRESS.md / dashboard]",
        "  classDef todo fill:#eceff1,stroke:#90a4ae",
        "  classDef doing fill:#fff3cd,stroke:#e0a800",
        "  classDef done fill:#d4edda,stroke:#28a745",
    ]
    for cid, status in st.items():
        lines.append(f"  class {cid} {cls[status]}")
    lines.append("```")
    return "\n".join(lines)


def render_md(s: dict) -> str:
    out = [
        "# PROGRESS（自動生成：`tools/update_status.py` が `status/status.json` から生成。手で編集しない）",
        "",
        f"最終更新: {_fmt_t(s.get('updated_at'))}",
        "",
        "## いまやっていること",
        "",
        f"**{s['current']['text']}**（開始 {_fmt_t(s['current'].get('started_at'))}）",
        "",
    ]
    r = s["run"]
    if r.get("total"):
        rate = f"{r['success_rate']*100:.1f}%" if r.get("success_rate") is not None else "-"
        out += [
            f"バッチ実行 [{r.get('label') or ''}]: {r['done']}/{r['total']} 件完了・成功率 {rate}・"
            f"{r.get('sec_per_episode') or '-'} 秒/件・ETA {_fmt_t(r.get('eta'))}",
            "",
        ]
    out += ["## 工程表", "", "| | Phase | 内容 | 予定h | 実績h | 開始 | 終了 | 成果物 |", "|---|---|---|---|---|---|---|---|"]
    for p in s["phases"]:
        out.append(
            f"| {ICON[p['status']]} | {p['id']} | {p['name']} | {p['planned_h']} | {p['actual_h'] if p['actual_h'] is not None else '-'} "
            f"| {_fmt_t(p['started_at'])} | {_fmt_t(p['finished_at'])} | {', '.join(f'`{a}`' for a in p['artifacts']) or '-'} |"
        )
    out += ["", "## 仮説", "", "| | ID | 仮説 | 状態 | 根拠 | 図 |", "|---|---|---|---|---|---|"]
    for h in s["hypotheses"]:
        out.append(f"| {ICON[h['status']]} | {h['id']} | {h['text']} | {h['status']} | {h['evidence'] or '-'} | {('`'+h['figure']+'`') if h['figure'] else '-'} |")
    out += ["", "## システム構成", "", "| | コンポーネント | 状態 |", "|---|---|---|"]
    for c in s["system"]:
        out.append(f"| {ICON[c['status']]} | {c['name']} | {c['status']} |")
    out += ["", _mermaid(s), ""]
    out += ["## 未解決の課題", ""]
    open_issues = [(i, x) for i, x in enumerate(s["issues"], 1) if not x.get("resolved_at")]
    out += [f"- ⚠️ #{i} {_fmt_t(x['at'])} {x['text']}" for i, x in open_issues] or ["- なし"]
    out += ["", "## 判断ログ（新しい順・詳細は `docs/decisions.md`）", ""]
    out += [f"- {_fmt_t(d['at'])} {d['text']}" for d in reversed(s["decisions"])] or ["- なし"]
    out += ["", "凡例: ✅完了 🔄作業中 ⬜未着手 ⚠️停止/要対応 ⏭スキップ 🟡部分成立 ❌不成立", ""]
    return "\n".join(out)


def render_html(s: dict) -> str:
    e = html.escape

    def badge(status: str) -> str:
        return f'<span class="b" style="background:{COLOR.get(status, "#eee")}">{ICON.get(status, "")} {e(status)}</span>'

    phases = "".join(
        f"<tr><td>{badge(p['status'])}</td><td><b>{p['id']}</b></td><td>{e(p['name'])}</td><td>{p['planned_h']}</td>"
        f"<td>{p['actual_h'] if p['actual_h'] is not None else '-'}</td><td>{_fmt_t(p['started_at'])}</td><td>{_fmt_t(p['finished_at'])}</td>"
        f"<td class='sm'>{'<br>'.join(e(a) for a in p['artifacts']) or '-'}</td></tr>"
        for p in s["phases"]
    )
    hyps = "".join(
        f"<tr><td>{badge(h['status'])}</td><td><b>{h['id']}</b></td><td>{e(h['text'])}</td><td class='sm'>{e(h['evidence'] or '-')}</td>"
        f"<td class='sm'>{e(h['figure'] or '-')}</td></tr>"
        for h in s["hypotheses"]
    )
    # 簡易フロー図（外部ライブラリ不要）
    st = {c["id"]: c for c in s["system"]}

    def node(cid: str) -> str:
        c = st[cid]
        return f'<div class="node" style="background:{COLOR[c["status"]]}">{ICON[c["status"]]} {e(c["name"])}</div>'

    flow = (
        '<div class="flow">'
        f'<div class="col">{node("sim")}<div class="arr">⇅</div>{node("policy")}<div class="arr">⇣</div>{node("harness")}</div>'
        '<div class="arr h">→</div>'
        f'<div class="col">{node("logger")}</div>'
        '<div class="arr h">→</div>'
        f'<div class="col">{node("classify")}{node("predict")}</div>'
        '<div class="arr h">→</div>'
        f'<div class="col">{node("progress")}</div>'
        "</div>"
    )
    r = s["run"]
    if r.get("total"):
        pct = 100 * r["done"] / r["total"]
        rate = f"{r['success_rate']*100:.1f}%" if r.get("success_rate") is not None else "-"
        run = (
            f'<div class="card"><h2>バッチ実行 {e(r.get("label") or "")}</h2>'
            f'<div class="bar"><div style="width:{pct:.1f}%"></div></div>'
            f'<p><b>{r["done"]}/{r["total"]}</b> 件完了（{pct:.1f}%）・成功 {r["successes"]} 件（{rate}）・'
            f'{r.get("sec_per_episode") or "-"} 秒/件・ETA <b>{_fmt_t(r.get("eta"))}</b>・更新 {_fmt_t(r.get("updated_at"))}</p></div>'
        )
    else:
        run = ""
    issues = "".join(
        f"<li>⚠️ #{i} {_fmt_t(x['at'])} {e(x['text'])}</li>" for i, x in enumerate(s["issues"], 1) if not x.get("resolved_at")
    ) or "<li>なし</li>"
    decisions = "".join(f"<li>{_fmt_t(d['at'])} {e(d['text'])}</li>" for d in reversed(s["decisions"][-10:])) or "<li>なし</li>"
    done_n = sum(p["status"] == "done" for p in s["phases"])
    return f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><meta http-equiv="refresh" content="30">
<title>進捗ダッシュボード</title>
<style>
body{{font-family:"Yu Gothic UI","Meiryo",sans-serif;margin:16px;background:#f6f7f9;color:#222}}
h1{{font-size:20px;margin:0 0 8px}} h2{{font-size:15px;margin:0 0 8px}}
.now{{background:#1f3a5f;color:#fff;padding:12px 16px;border-radius:8px;font-size:18px}}
.now small{{opacity:.75;font-size:12px;margin-left:8px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px}}
.card{{background:#fff;border-radius:8px;padding:12px;box-shadow:0 1px 2px rgba(0,0,0,.08);margin-top:12px}}
.grid .card{{margin-top:0}}
table{{border-collapse:collapse;width:100%;font-size:13px}} td,th{{border-bottom:1px solid #eee;padding:4px 6px;text-align:left;vertical-align:top}}
.b{{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;white-space:nowrap}}
.sm{{font-size:11px;color:#555}}
.bar{{background:#e9ecef;border-radius:6px;height:14px;overflow:hidden}} .bar div{{background:#28a745;height:100%}}
.flow{{display:flex;align-items:center;gap:6px;flex-wrap:wrap}} .col{{display:flex;flex-direction:column;gap:6px;align-items:center}}
.node{{border:1px solid #bbb;border-radius:6px;padding:6px 8px;font-size:12px;max-width:190px;text-align:center}}
.arr{{color:#888}} .arr.h{{font-size:20px}}
ul{{margin:0;padding-left:18px;font-size:13px}}
.foot{{font-size:11px;color:#777;margin-top:10px}}
</style></head><body>
<h1>Lab-to-Production Reliability Gap × Contact-Signal Failure Prediction</h1>
<div class="now">いま：<b>{e(s['current']['text'])}</b><small>開始 {_fmt_t(s['current'].get('started_at'))}</small></div>
{run}
<div class="card"><h2>工程表（{done_n}/{len(s['phases'])} 完了）</h2><table>
<tr><th>状態</th><th>Phase</th><th>内容</th><th>予定h</th><th>実績h</th><th>開始</th><th>終了</th><th>成果物</th></tr>{phases}</table></div>
<div class="card"><h2>仮説</h2><table><tr><th>状態</th><th>ID</th><th>仮説</th><th>根拠</th><th>図</th></tr>{hyps}</table></div>
<div class="card"><h2>システム構成</h2>{flow}</div>
<div class="grid">
<div class="card"><h2>未解決の課題</h2><ul>{issues}</ul></div>
<div class="card"><h2>判断ログ（新しい順・最大10件）</h2><ul>{decisions}</ul></div>
</div>
<div class="foot">最終更新 {_fmt_t(s.get('updated_at'))} ／ 30秒ごとに自動再読み込み ／ 生成元 status/status.json</div>
</body></html>
"""


def render(s: dict | None = None) -> None:
    s = s or load()
    PROGRESS_MD.write_text(render_md(s), encoding="utf-8")
    DASHBOARD.write_text(render_html(s), encoding="utf-8")


# ---------------------------------------------------------------- CLI
def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("render")
    a = sub.add_parser("current"); a.add_argument("text")
    a = sub.add_parser("phase"); a.add_argument("id"); a.add_argument("status", choices=PHASE_STATES); a.add_argument("--artifact", action="append")
    a = sub.add_parser("hyp"); a.add_argument("id"); a.add_argument("status", choices=HYP_STATES); a.add_argument("--evidence"); a.add_argument("--figure")
    a = sub.add_parser("system"); a.add_argument("id"); a.add_argument("status", choices=SYS_STATES)
    a = sub.add_parser("decision"); a.add_argument("text")
    a = sub.add_parser("issue"); a.add_argument("text")
    a = sub.add_parser("resolve"); a.add_argument("n", type=int)
    a = sub.add_parser("run"); a.add_argument("--label"); a.add_argument("--done", type=int, required=True)
    a.add_argument("--total", type=int, required=True); a.add_argument("--successes", type=int, required=True); a.add_argument("--sec", type=float)
    args = ap.parse_args(argv)

    if args.cmd in (None, "render"):
        save(load())
    elif args.cmd == "current":
        set_current(args.text)
    elif args.cmd == "phase":
        set_phase(args.id, args.status, args.artifact)
    elif args.cmd == "hyp":
        set_hypothesis(args.id, args.status, args.evidence, args.figure)
    elif args.cmd == "system":
        set_system(args.id, args.status)
    elif args.cmd == "decision":
        add_decision(args.text)
    elif args.cmd == "issue":
        add_issue(args.text)
    elif args.cmd == "resolve":
        resolve_issue(args.n)
    elif args.cmd == "run":
        update_run(args.done, args.total, args.successes, args.sec, args.label)
    print(f"updated: {PROGRESS_MD.relative_to(ROOT)}, {DASHBOARD.relative_to(ROOT)}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
