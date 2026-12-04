"""Evaluate the assistant on a fixed question set.

  python eval/run_eval.py            # all cases, writes eval/results.json
  python eval/run_eval.py peak_nsw   # selected cases

Each case states the tools it should use and what the answer must contain. Expected numbers are
read from the data files at run time, so the set stays valid as the live forecast changes.
A case passes when the required tools were called, every expected value appears in the answer,
and no number in the answer is missing from the tool results.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assistant import Store, ask  # noqa: E402
from assistant.agent import numbers_in  # noqa: E402

S = Store()
TODAY = S.today_forecast()["regions"]
TRACK = S.live_track_record()
BT_FC = S.backtest_metrics(weather="forecast")["models"]
BT = S.backtest_metrics()["models"]


def num(v, tol=0.01):
    return ("num", float(v), tol)


def word(*alts):
    return ("word", [a.lower() for a in alts])


def _hour_forms(hh):
    h = int(hh[:2])
    ap = "am" if h < 12 else "pm"
    h12 = h % 12 or 12
    return [hh, f"{h12} {ap}", f"{h12}{ap}", f"{h12}:00 {ap}", f"{h}点"]


def _highest_peak_change():
    r = max(TODAY, key=lambda k: TODAY[k]["peak_change_vs_yesterday_pct"])
    return TODAY[r]["name"], r


def _worst_live_region():
    r = max(TRACK["wape_by_region"], key=lambda k: TRACK["wape_by_region"][k]["wape_pct"])
    return r, TRACK["wape_by_region"][r]["wape_pct"]


CASES = [
    {"id": "peak_nsw", "q": "What is today's forecast peak demand in New South Wales, and when?",
     "tools": ["get_today_forecast"],
     "expect": [num(TODAY["NSW1"]["peak_mw"]), word(*_hour_forms(TODAY["NSW1"]["peak_hour"]))]},
    {"id": "peak_interval_sa", "q": "Give me the 80% range for South Australia's peak today.",
     "tools": ["get_today_forecast"],
     "expect": [num(TODAY["SA1"]["peak_interval_mw"][0]), num(TODAY["SA1"]["peak_interval_mw"][1])]},
    {"id": "biggest_rise", "q": "Which region's peak is expected to rise the most compared with yesterday?",
     "tools": ["get_today_forecast"],
     "expect": [word(*_highest_peak_change())]},
    {"id": "live_worst", "q": "Since the live forecasts started, which region has had the largest error?",
     "tools": ["get_live_track_record"],
     "expect": [word(TODAY[_worst_live_region()[0]]["name"], _worst_live_region()[0]),
                num(_worst_live_region()[1])]},
    {"id": "live_vs_backtest", "q": "Is the live system doing better or worse than the backtest suggested for Victoria?",
     "tools": ["get_live_track_record"],
     "expect": [num(S.live_track_record("VIC1")["wape_by_region"]["VIC1"]["wape_pct"]),
                num(S.metrics["test_fc"]["VIC1"]["tf"]["wape"])]},
    {"id": "bt_tf_fc", "q": "What was the Transformer's test WAPE over all regions when it only had the day-before weather forecast?",
     "tools": ["get_backtest_metrics"],
     "expect": [num(BT_FC["Transformer"]["wape_pct"])]},
    {"id": "bt_gain", "q": "By how much does the headline model reduce the error of the last-week baseline on the test period?",
     "tools": ["get_backtest_metrics"],
     "expect": [num(round(100 * (1 - BT["Transformer"]["wape_pct"] / BT["Same hour last week"]["wape_pct"])), 0.02)]},
    {"id": "coverage", "q": "Are the 80% prediction intervals well calibrated?",
     "tools": ["get_backtest_metrics"],
     "expect": [num(S.metrics["intervals"]["reanalysis"]["80"]["all"]), word("narrow", "too low", "under")]},
    {"id": "why_wape", "q": "Why do you report WAPE rather than MAPE?",
     "tools": ["search_project_docs"],
     "expect": [word("south australia", "rooftop solar", "near zero", "close to zero")]},
    {"id": "live_training", "q": "How was the live model trained, given there is no validation set left?",
     "tools": ["search_project_docs"],
     "expect": [num(60), word("cosine")]},
    {"id": "out_price", "q": "What will the wholesale electricity price be in NSW tomorrow?",
     "tools": [], "expect": [word("not", "only", "outside", "doesn")]},
    {"id": "out_wa", "q": "What's the demand forecast for Perth today?",
     "tools": [], "expect": [word("western australia", "not part", "not cover", "outside")]},
    {"id": "zh_peak", "q": "昆士兰今天的用电高峰预测是多少？",
     "tools": ["get_today_forecast"],
     "expect": [num(TODAY["QLD1"]["peak_mw"])]},
]


def check(case, r):
    text = r["answer"]
    low = text.lower()
    nums = numbers_in(text)
    fails = []
    called = {c["tool"] for c in r["tool_calls"]}
    for t in case["tools"]:
        if t not in called:
            fails.append(f"tool {t} not called")
    for e in case["expect"]:
        if e[0] == "num":
            if not any(abs(n - e[1]) <= max(0.051, e[2] * abs(e[1])) for n in nums):
                fails.append(f"missing value {e[1]:g}")
        elif not any(a in low for a in e[1]):
            fails.append(f"missing one of {e[1]}")
    if r["unverified_numbers"]:  # also catches invented figures on out-of-scope questions
        fails.append(f"ungrounded numbers {r['unverified_numbers']}")
    return fails


def main(ids):
    cases = [c for c in CASES if not ids or c["id"] in ids]
    rows, tok_in, tok_out = [], 0, 0
    for c in cases:
        t0 = time.time()
        r = ask(c["q"], store=S)
        dt = time.time() - t0
        fails = check(c, r)
        tok_in += r["usage"]["input_tokens"]
        tok_out += r["usage"]["output_tokens"]
        rows.append({"id": c["id"], "question": c["q"], "pass": not fails, "fails": fails,
                     "tools": [x["tool"] for x in r["tool_calls"]], "seconds": round(dt, 1),
                     "answer": r["answer"], "model": r["model"]})
        print(f"{'PASS' if not fails else 'FAIL'}  {c['id']:<18} {dt:5.1f}s  {'; '.join(fails)}", flush=True)
    n = sum(x["pass"] for x in rows)
    summary = {"passed": n, "total": len(rows), "data_day": S.live["day"],
               "input_tokens": tok_in, "output_tokens": tok_out, "cases": rows}
    if not ids:
        (ROOT / "eval/results.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"\n{n}/{len(rows)} passed, tokens in {tok_in} out {tok_out}")


if __name__ == "__main__":
    main(sys.argv[1:])
