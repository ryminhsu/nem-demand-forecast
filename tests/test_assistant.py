"""Offline tests: the tools on the committed files, and the tool-use loop with a scripted client."""
from types import SimpleNamespace as NS

import pytest

from assistant import Store, ask, unverified_numbers
from assistant.tools import ToolError, run_tool


@pytest.fixture(scope="module")
def store():
    return Store()


def test_today_forecast_summary(store):
    out = store.today_forecast()
    assert set(out["regions"]) == {"NSW1", "QLD1", "VIC1", "SA1", "TAS1"}
    nsw = out["regions"]["NSW1"]
    fc = store.live["regions"]["NSW1"]["forecast"]
    assert nsw["peak_mw"] == max(fc)
    assert nsw["peak_hour"] == f"{fc.index(max(fc)):02d}:00"
    lo, hi = nsw["peak_interval_mw"]
    assert lo <= nsw["peak_mw"] <= hi
    assert "hourly" not in nsw


def test_today_forecast_region(store):
    out = store.today_forecast("sa")  # lower case and no trailing 1 are accepted
    assert list(out["regions"]) == ["SA1"]
    assert len(out["regions"]["SA1"]["hourly"]) == 24


def test_unknown_region(store):
    with pytest.raises(ToolError, match="Western Australia"):
        store.today_forecast("WA")


def test_track_record(store):
    out = store.live_track_record()
    assert out["scored_days"] >= 1
    for r in out["wape_by_region"].values():
        assert 0 < r["wape_pct"] < 50
    one = store.live_track_record("VIC1", last_days=3)
    assert one["scored_days"] <= 3
    assert all(d["region"] == "VIC1" for d in one["daily"])


def test_backtest(store):
    out = store.backtest_metrics(weather="forecast")
    assert out["models"]["Transformer"]["wape_pct"] == store.metrics["test_fc_all"]["tf"]["wape"]
    reg = store.backtest_metrics("NSW1")
    assert reg["interval_coverage_pct"]["80"]["achieved"] == store.metrics["intervals"]["reanalysis"]["80"]["NSW1"]
    with pytest.raises(ToolError):
        store.backtest_metrics(weather="satellite")


def test_docs_search(store):
    hits = store.search_docs("why WAPE instead of MAPE")["results"]
    assert hits and any("rooftop solar" in h["text"] for h in hits)
    hits = store.search_docs("live model epochs cosine")["results"]
    assert any("60 epochs" in h["text"] for h in hits)


def test_run_tool_unknown(store):
    with pytest.raises(ToolError):
        run_tool(store, "get_price", {})


def test_unverified_numbers():
    results = [{"peak_mw": 12431, "wape_pct": 3.34, "naive": 9.52}]
    assert unverified_numbers("Peak 12,431 MW at 17:00, WAPE 3.34%.", results) == []
    # derived: 9.52 - 3.34 = 6.18, and 3.34 / 9.52 - 1 = -64.9%
    assert unverified_numbers("6.18 points lower, a 64.9% cut.", results) == []
    assert unverified_numbers("Peak 13,000 MW.", results) == [13000.0]


# ---- loop with a scripted client -------------------------------------------

def _resp(stop, *blocks):
    return NS(stop_reason=stop, content=list(blocks), model="test-model",
              usage=NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0))


class ScriptedClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append({**kw, "messages": list(kw["messages"])})
        return self.responses.pop(0)


def test_loop_runs_tools_and_checks_numbers(store):
    peak = store.today_forecast()["regions"]["NSW1"]["peak_mw"]
    client = ScriptedClient([
        _resp("tool_use",
              NS(type="thinking", thinking=""),
              NS(type="tool_use", id="t1", name="get_today_forecast", input={"region": "NSW1"}),
              NS(type="tool_use", id="t2", name="get_today_forecast", input={"region": "WA"})),
        _resp("end_turn", NS(type="text", text=f"NSW peaks at {peak:,} MW. Ignore 99999 and 4321.")),
    ])
    r = ask("When does NSW peak today?", client=client, store=store)
    assert [c["ok"] for c in r["tool_calls"]] == [True, False]
    # both results go back in one user message, the failed one flagged as an error
    sent = client.requests[1]["messages"][-1]["content"]
    assert [b["tool_use_id"] for b in sent] == ["t1", "t2"]
    assert sent[1]["is_error"] and "not part of the NEM" in sent[1]["content"]
    # the assistant turn is sent back whole, thinking block included
    assert client.requests[1]["messages"][-2]["content"][0].type == "thinking"
    assert r["unverified_numbers"] == [99999.0, 4321.0]
    assert r["usage"]["input_tokens"] == 20


def test_loop_refusal(store):
    r = ask("x", client=ScriptedClient([_resp("refusal")]), store=store)
    assert r["stop_reason"] == "refusal" and r["tool_calls"] == []
