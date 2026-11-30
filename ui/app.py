"""Streamlit client. Background streams never call Streamlit APIs or retain history prompts."""
import json
import os
import queue
import threading
import time
import uuid
from datetime import datetime

import httpx
import pandas as pd
import streamlit as st

API = os.getenv("GATEWAY_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="Inference Observatory", page_icon="◈", layout="wide")
st.markdown("""<style>
[data-testid="stAppViewContainer"]{background:#f5f8fb}
[data-testid="stSidebar"]{background:#142338}
[data-testid="stSidebar"] *{color:#142338}
.block-container{padding-top:2rem;max-width:1600px}
h1{letter-spacing:-1.1px;color:#1e344b;font-weight:650!important}
h2,h3{color:#29465b}
[data-testid="stMetric"]{background:white;border:1px solid #e0e8ef;border-radius:10px;padding:16px 20px}
[data-testid="stMetricLabel"]{color:#71859a}
[data-testid="stMetricValue"]{font-size:1.8rem}
[data-testid="stVerticalBlockBorderWrapper"]{background:white;border-radius:12px}
.eyebrow{font-size:11px;letter-spacing:2px;color:#7b91a5;font-weight:600}
.subtitle{color:#74899b;font-size:14px;margin-top:-12px;margin-bottom:24px}
.formula{font-family:monospace;background:#f1f7f8;padding:18px;border-radius:8px;color:#568179}
</style>""", unsafe_allow_html=True)


def get(path):
    response = httpx.get(API + path, timeout=3)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=10)
def models():
    return get("/v1/models")


def milliseconds(value):
    return "—" if value is None else f"{value:.1f} ms"


def render_trace(trace):
    st.subheader("Routing decision")
    st.caption(f"Request {trace['id'][:12]} · {trace['status']}")
    st.write(trace.get("reason", "Waiting for a ready replica."))
    selected = trace.get("selected")
    if not selected:
        return
    st.info(f"{selected['node']} / {selected['replica_id']} · {selected['profile']}")
    a, b = st.columns(2)
    a.metric("Predicted TTFT", milliseconds(selected["ttft_ms"]))
    b.metric("Observed TTFT", milliseconds(trace.get("actual_ttft_ms")))
    a.metric("Predicted TPOT", milliseconds(selected["tpot_ms"]))
    b.metric("Observed TPOT", milliseconds(trace.get("actual_tpot_ms")))
    st.caption("Remaining TTFT components; total prediction also includes elapsed gateway time.")
    st.bar_chart(pd.DataFrame({"Milliseconds": selected["parts_ms"]}), color="#299b89", horizontal=True)
    st.caption(f"Reusable prefix estimate: {selected['cached_tokens']} tokens · {selected['cache_location']} · Calibration: {selected['calibration_source']}")
    if selected.get("cache_decision") == "recompute":
        st.caption("Cached blocks were found, but estimated transfer plus warm prefill exceeds recomputation cost.")
    if "observed_cached_tokens" in trace:
        st.caption(f"Engine-reported cached tokens: {trace['observed_cached_tokens'] if trace['observed_cached_tokens'] is not None else 'unknown'}")
    with st.expander("Compare candidate replicas"):
        st.dataframe(pd.DataFrame([{k: c[k] for k in ("replica_id", "node", "profile", "ttft_ms", "tpot_ms", "cached_tokens", "meets_slo")} for c in trace.get("candidates", [])]), hide_index=True, use_container_width=True)
    if trace.get("error"):
        st.error(trace["error"])


def stream_request(payload, rid, events, stop):
    # One private queue per browser session. Only this active request contains prompt/output.
    try:
        with httpx.Client(timeout=httpx.Timeout(300, connect=5)) as client:
            with client.stream("POST", API + "/v1/infer", json=payload, headers={"X-Request-ID": rid}) as response:
                if not response.is_success:
                    body = json.loads(response.read())
                    raise RuntimeError(str(body.get("detail", response.status_code)))
                event = "message"
                for line in response.iter_lines():
                    if stop.is_set():
                        break
                    if line.startswith("event: "):
                        event = line[7:]
                    elif line.startswith("data: "):
                        events.put((event, json.loads(line[6:])))
    except Exception as exc:
        if not stop.is_set():
            events.put(("error", {"message": str(exc)}))
    finally:
        events.put(("closed", {}))


with st.sidebar:
    st.markdown("## ◈ Inference\n### Observatory")
    st.caption("LOCAL WORKSPACE")
    page = st.radio("Navigation", ["Playground", "Dashboard"], label_visibility="collapsed")
    # st.divider()
    # st.write("SLO-aware serving")
    # st.caption("Inspect every decision.\n\nMeasure every response.")
    # st.caption("Qwen · vLLM · whole-GPU serving")

st.markdown('<div class="eyebrow">INFERENCE CONTROL ROOM</div>', unsafe_allow_html=True)
st.title("Prompt. Route. Observe." if page == "Playground" else "Your serving fleet, in focus.")
st.markdown('<p class="subtitle">Set latency targets. Inspect replica selection. Follow capacity changes.</p>', unsafe_allow_html=True)

try:
    catalog = models()
except (httpx.HTTPError, ValueError):
    st.error("Cannot reach the gateway. Start the backend services and refresh this page.")
    st.stop()
if catalog["mode"] == "simulation":
    st.info("SIMULATION · Generated text, token counts, cache behavior, and latency predictions are synthetic. No model is downloaded.")
# else:
    # st.info("REAL GPU INFERENCE · Qwen runs on your NVIDIA GPU. One replica; predictions show their calibration source. Distributed cache is optional.")


@st.fragment(run_every="2s")
def overview():
    try:
        snapshot = get("/v1/dashboard")
    except (httpx.HTTPError, ValueError):
        st.warning("Backend unavailable. Reconnecting…")
        return
    m = snapshot["metrics"]
    columns = st.columns(4)
    for column, label, value in zip(columns, ["Requests / second", "Ready / pending replicas", "Queued requests", "SLO attainment"],
                                    [f"{m['request_rate']:.2f}", f"{m['ready_replicas']} / {m['pending_replicas']}", m["queue_depth"],
                                     "—" if m["slo_attainment"] is None else f"{m['slo_attainment']:.1%}"]):
        column.metric(label, value)
    if snapshot.get("warning"):
        st.warning(snapshot["warning"])


overview()
if "run" not in st.session_state:
    st.session_state.run = None

if page == "Playground":
    left, right = st.columns([1.1, 1], gap="large")
    with left, st.container(border=True):
        st.subheader("Request playground")
        st.caption("BEST EFFORT · Requests still run when no replica meets both targets.")
        model = st.selectbox("Model", [m["id"] for m in catalog["models"]])
        prompt = st.text_area("Prompt", "Explain how distributed systems coordinate independent workers.", height=180)
        a, b, c = st.columns(3)
        max_output = next(m["max_output_tokens"] for m in catalog["models"] if m["id"] == model)
        maximum = a.number_input("Max output tokens", 1, max_output, min(512, max_output))
        ttft = b.number_input("TTFT target · ms", 1, 300000, 500)
        tpot = c.number_input("TPOT target · ms", 1, 30000, 50)
        if st.button("▶ Run inference", type="primary", use_container_width=True):
            previous = st.session_state.run
            if previous and previous["status"] in ("queued", "executing"):
                st.warning("Cancel or finish the current request first.")
            elif not prompt.strip():
                st.error("Enter a prompt.")
            else:
                rid = uuid.uuid4().hex
                events, stop = queue.Queue(), threading.Event()
                run = {"id": rid, "events": events, "stop": stop, "status": "queued", "text": "", "trace": None, "error": None}
                st.session_state.run = run
                threading.Thread(target=stream_request, args=({"model": model, "prompt": prompt, "max_tokens": maximum,
                                 "slo": {"ttft_ms": ttft, "tpot_ms": tpot}}, rid, events, stop), daemon=True).start()

    @st.fragment(run_every="500ms")
    def live_result():
        run = st.session_state.run
        if run is None:
            st.caption("Run a prompt to see streamed output and its routing trace.")
            st.markdown('<div class="formula">TTFT = queue + lookup + transfer + prefill + overhead</div>', unsafe_allow_html=True)
            return
        while not run["events"].empty():
            event, data = run["events"].get_nowait()
            if run["stop"].is_set():
                continue
            if event == "metadata":
                run.update(trace=data, status="executing")
            elif event == "token":
                run["text"] += data["text"]
            elif event == "complete":
                run.update(trace=data, status="completed")
            elif event == "error":
                run.update(error=data["message"], status="failed")
            elif event == "closed" and run["status"] in ("queued", "executing"):
                run.update(error="Stream ended before completion", status="failed")
        st.subheader("Response")
        st.caption(run["status"].upper())
        if run["status"] in ("queued", "executing") and st.button("■ Cancel request", key="cancel"):
            try:
                response = httpx.post(API + f"/v1/requests/{run['id']}/cancel", timeout=3)
                response.raise_for_status()
                run["stop"].set()
                run["status"] = "cancelled"
                if run["trace"]:
                    run["trace"]["status"] = "cancelled"
            except httpx.HTTPError:
                st.error("Could not confirm cancellation. Try again.")
        if run["error"]:
            st.error(run["error"])
        # Plain text prevents model output becoming HTML or markdown UI controls.
        st.text(run["text"] or "Waiting for an available replica…")
        st.divider()
        if run["trace"]:
            render_trace(run["trace"])
    with right, st.container(border=True):
        live_result()
else:
    @st.fragment(run_every="2s")
    def dashboard():
        try:
            snapshot = get("/v1/dashboard")
        except (httpx.HTTPError, ValueError):
            st.warning("Dashboard temporarily unavailable; retrying.")
            return
        requests = snapshot["requests"]
        completed = [r for r in reversed(requests) if r["status"] == "completed"][-30:]
        a, b = st.columns([1.2, 1])
        with a, st.container(border=True):
            st.subheader("Latency over recent requests")
            st.caption("TTFT · milliseconds")
            if completed:
                st.line_chart(pd.DataFrame({"Predicted": [r["selected"]["ttft_ms"] for r in completed],
                                           "Observed": [r.get("actual_ttft_ms") for r in completed]}), color=["#9ba8ba", "#148b7c"])
            else:
                st.caption("Complete a request to see latency measurements.")
        with b, st.container(border=True):
            st.subheader("Reusable prefix")
            st.caption("Estimated tokens; synthetic in simulation mode")
            if completed:
                st.bar_chart(pd.DataFrame({"Tokens": [r["selected"]["cached_tokens"] for r in completed]}), color="#2eab95")
            else:
                st.caption("Cache estimates will appear here.")
        with st.container(border=True):
            st.subheader("Replica fleet")
            st.caption(f"Allocation: {snapshot['allocation_backend']}")
            for node in sorted({r["node"] for r in snapshot["replicas"]}):
                st.markdown(f"**{node}**")
                st.dataframe(pd.DataFrame([{k: r[k] for k in ("id", "model", "profile", "state", "active", "telemetry_stale")} for r in snapshot["replicas"] if r["node"] == node]), hide_index=True, use_container_width=True)
            if not snapshot["replicas"]:
                st.caption("Waiting for workers to register.")
        a, b = st.columns([1.2, 1])
        with a, st.container(border=True):
            st.subheader("Request inspection")
            st.caption(f"{snapshot['metrics'].get('rejected', 0)} rejected requests · prompt content is not retained")
            if requests:
                ids = [r["id"] for r in requests]
                rid = st.selectbox("Request", ids, format_func=lambda value: value[:12], key="inspect")
                trace = next(r for r in requests if r["id"] == rid)
                render_trace(trace)
            else:
                st.caption("No requests yet.")
        with b, st.container(border=True):
            st.subheader("Scaling timeline")
            for event in snapshot["events"][:30]:
                st.caption(f"{datetime.fromtimestamp(event['timestamp']).strftime('%H:%M:%S')} · {event['kind']}")
                st.write(event["message"])
                st.caption(event.get("replica_id", "") + (f" · desired {event['desired']}" if "desired" in event else ""))
            if not snapshot["events"]:
                st.caption("Controller events will appear here.")
        st.caption(f"Refreshes every 2 seconds · updated {datetime.fromtimestamp(snapshot['timestamp']).strftime('%H:%M:%S')}")
    dashboard()
