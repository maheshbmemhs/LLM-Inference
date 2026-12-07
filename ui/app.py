"""Streamlit client. Background streams never call Streamlit APIs or retain history prompts."""
import hashlib
import json
import os
import queue
import threading
import uuid
from datetime import datetime

import httpx
import pandas as pd
import streamlit as st

API = os.getenv("GATEWAY_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="Inference Observatory", page_icon="◈", layout="wide")
st.markdown("""<style>
[data-testid="stAppViewContainer"]{background:#f4f7fb}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#101c2d 0%,#192b42 100%)}
[data-testid="stSidebar"] *{color:#e7edf5}
[data-testid="stSidebar"] [data-testid="stTextInput"] [data-baseweb="input"]{background:#fff!important;border-color:#9eafc3}
[data-testid="stSidebar"] [data-testid="stTextInput"] input{background:#fff!important;color:#17283d!important;-webkit-text-fill-color:#17283d!important;caret-color:#17283d}
[data-testid="stSidebar"] [data-testid="stTextInput"] input::placeholder{color:#60758d!important;opacity:1}
[data-testid="stSidebar"] [data-testid="stTextInput"] [data-baseweb="input"]:focus-within{border-color:#299b89;box-shadow:0 0 0 2px #299b8933}
[data-testid="stSidebar"] [data-testid="stTextInput"] button,[data-testid="stSidebar"] [data-testid="stTextInput"] button *{color:#52657c!important;fill:#52657c!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#9eafc3}
[data-testid="stSidebar"] [data-testid="stRadio"] label{border-radius:8px;padding:5px 8px}
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"]{background:transparent!important;border:0;box-shadow:none}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"]{background:transparent}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:#ffffff12}
[data-testid="stMain"] h1,[data-testid="stMain"] h2,[data-testid="stMain"] h3{color:#17283d!important}
[data-testid="stMain"] h3{font-size:1.2rem!important;letter-spacing:-.2px}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p{color:#52657c}
.block-container{padding:2rem 2.5rem 3rem;max-width:1500px}
h1{letter-spacing:-1.2px;font-weight:700!important}
h2,h3{color:#21364e!important}
[data-testid="stMetric"]{background:#fff;border:1px solid #e5eaf1;border-radius:12px;padding:15px 18px;box-shadow:0 2px 8px #18324a08}
[data-testid="stMetricLabel"]{color:#708198}
[data-testid="stMetricValue"]{font-size:1.5rem!important;color:#17283d}
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border:1px solid #e5eaf1;border-radius:14px}
.eyebrow{font-size:11px;letter-spacing:1.8px;color:#60758d;font-weight:700}
.brand{font-size:19px;font-weight:700;line-height:1.2;color:#fff!important;margin:8px 0 22px}
.brand-mark{display:inline-flex;width:32px;height:32px;align-items:center;justify-content:center;margin-right:9px;border-radius:10px;background:#1f806f;color:white!important}
.status-pill{display:inline-block;border-radius:20px;padding:6px 11px;font-size:11px;font-weight:700;letter-spacing:.5px}
.status-healthy{background:#e5f5ee;color:#177151}
.status-waiting{background:#fff4dc;color:#966400}
.status-degraded{background:#fde9e8;color:#a23834}
.formula{font-family:monospace;background:#f1f7f8;padding:18px;border-radius:8px;color:#568179}
</style>""", unsafe_allow_html=True)


def get(path, api_key=None, params=None):
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    response = httpx.get(API + path, headers=headers, params=params, timeout=3)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=10)
def models():
    response = httpx.get(API + "/v1/models", params={"details": "true"}, timeout=3)
    response.raise_for_status()
    body = response.json()
    if "models" in body:
        return body
    return {
        "mode": response.headers.get("X-Inference-Mode", "unknown"),
        "models": [
            {"id": item["id"], "max_output_tokens": item.get("max_output_tokens", 1024),
             "context_limit": item.get("context_limit")}
            for item in body.get("data", [])
        ],
    }


def api_error(response):
    try:
        body = response.json()
    except ValueError:
        return f"Service returned HTTP {response.status_code}"
    error = body.get("error", {})
    return error.get("message", f"Service returned HTTP {response.status_code}")


def milliseconds(value):
    return "—" if value is None else f"{value:.1f} ms"


def continue_conversation(conversation_id):
    st.session_state["playground_conversation"] = conversation_id
    st.session_state["run"] = None
    st.session_state["navigation_page"] = "Playground"


def clear_response():
    st.session_state["run"] = None


def select_conversation(widget_key):
    st.session_state["playground_conversation"] = st.session_state[widget_key]
    clear_response()


def new_conversation():
    st.session_state["playground_conversation"] = None
    st.session_state["playground_prompt"] = ""
    clear_response()


def conversation_label(item):
    preview = " ".join((item.get("preview") or "").split())
    if len(preview) > 60:
        preview = preview[:60] + "…"
    return f"{preview or 'Untitled conversation'} · {item.get('updated_at') or item.get('created_at') or 'Time unavailable'}"


def render_trace(trace, include_candidates=True):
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
    # st.caption("Remaining TTFT components; total prediction also includes elapsed gateway time.")
    st.caption("Predicted TTFT breakdown")
 
    st.bar_chart(pd.DataFrame({"Milliseconds": selected["parts_ms"]}), color="#299b89", horizontal=True)
    st.caption(f"Reusable prefix estimate: {selected['cached_tokens']} tokens · {selected['cache_location']} · Calibration: {selected['calibration_source']}")
    if selected["cache_location"] == "unknown":
        st.caption("Local vLLM cache hits cannot be predicted before dispatch in this mode; observed hits appear after inference.")
    if selected.get("cache_decision") == "recompute":
        st.caption("Cached blocks were found, but estimated transfer plus warm prefill exceeds recomputation cost.")
    if "observed_cached_tokens" in trace:
        st.caption(f"Engine-reported cached tokens: {trace['observed_cached_tokens'] if trace['observed_cached_tokens'] is not None else 'unknown'}")
    if include_candidates:
        with st.expander("Compare candidate replicas"):
            st.dataframe(pd.DataFrame([{k: c[k] for k in ("replica_id", "node", "profile", "ttft_ms", "tpot_ms", "cached_tokens", "meets_slo")} for c in trace.get("candidates", [])]), hide_index=True, use_container_width=True)
    if trace.get("error"):
        st.error(trace["error"])


def close_stream(run):
    run["stop"].set()
    control = run.get("connection") or {}
    lock = control.get("lock")
    if lock is not None:
        with lock:
            response = control.get("response")
            if response is not None:
                response.close()


def stream_request(payload, rid, events, stop, api_key, control):
    # One private queue per browser session. Only this active request contains prompt/output.
    try:
        headers = {"X-Request-ID": rid}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        with httpx.Client(timeout=httpx.Timeout(300, connect=5)) as client:
            with client.stream("POST", API + "/v1/chat/completions", json=payload, headers=headers) as response:
                with control["lock"]:
                    control["response"] = response
                    if stop.is_set():
                        response.close()
                if not response.is_success:
                    response.read()
                    raise RuntimeError(api_error(response))
                rid = response.headers.get("x-request-id", rid)
                events.put(
                    (
                        "accepted",
                        {
                            "id": rid,
                            "conversation_id": response.headers.get("x-conversation-id"),
                        },
                    )
                )
                event = "message"
                for line in response.iter_lines():
                    if stop.is_set():
                        break
                    if line.startswith("event: "):
                        event = line[7:]
                    elif line.startswith("data: "):
                        value = line[6:]
                        if value == "[DONE]":
                            events.put(("complete", {}))
                            break
                        item = json.loads(value)
                        if event == "routing":
                            events.put(("routing", item))
                        elif event == "message" and "choices" in item:
                            events.put(("running", {"id": rid}))
                            choice = item["choices"][0]
                            delta = choice.get("delta", {})
                            if delta.get("content"):
                                events.put(("token", {"text": delta["content"]}))
                        elif event == "message" and "error" in item:
                            events.put(("error", item["error"]))
                        else:
                            events.put((event, item))
                        event = "message"
    except Exception as exc:
        if not stop.is_set():
            events.put(("error", {"message": str(exc)}))
    finally:
        with control["lock"]:
            control["response"] = None
        events.put(("closed", {}))


with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-mark">◈</span>Inference<br>&nbsp;&nbsp;&nbsp;Observatory</div>', unsafe_allow_html=True)
    st.caption("SLO-AWARE MODEL SERVING")
    page = st.radio(
        "Navigation", ["Overview", "Playground"],
        label_visibility="collapsed", key="navigation_page",
    )
    api_key = st.text_input("User API key", type="password", key="user_api_key")
    api_key = api_key.strip() or None
    with st.expander("Create a user (admin)"):
        st.caption("Use the deployment admin key only here. It is not used for inference.")
        admin_key = st.text_input("Admin API key", type="password", key="admin_api_key")
        new_user_name = st.text_input("New user name", key="new_user_name")
        created_api_key = None
        if st.button("Create user", key="create_user"):
            try:
                created = httpx.post(
                    API + "/v1/org/users",
                    headers={"Authorization": f"Bearer {admin_key}"},
                    json={"name": new_user_name},
                    timeout=5,
                )
                if created.status_code != 201:
                    st.error(api_error(created))
                else:
                    created_api_key = created.json()["api_key"]
                    st.success("User created. Copy this key now; it will not be shown again.")
            except httpx.HTTPError:
                st.error("Could not reach the user service.")
        if created_api_key:
            st.code(created_api_key)

key_identity = hashlib.sha256(api_key.encode()).hexdigest() if api_key else None
if st.session_state.get("conversation_key_identity") != key_identity:
    old_run = st.session_state.get("run")
    if old_run:
        old_run["stop"].set()
    st.session_state["run"] = None
    st.session_state["playground_conversation"] = None
    st.session_state.pop("pending_conversation", None)
    st.session_state.pop("conversation_before", None)
    st.session_state.pop("history_before", None)
    st.session_state.pop("playground_prompt", None)
    for key in list(st.session_state):
        if key.startswith("conversation_picker_"):
            del st.session_state[key]
    st.session_state["conversation_key_identity"] = key_identity

if "pending_conversation" in st.session_state:
    st.session_state["playground_conversation"] = st.session_state.pop("pending_conversation")

try:
    catalog = models()
except (httpx.HTTPError, ValueError):
    st.error("Cannot reach the gateway. Start the backend services and refresh this page.")
    st.stop()
if catalog["mode"] == "simulation":
    st.info("SIMULATION · Generated text, token counts, cache behavior, and latency predictions are synthetic. No model is downloaded; responses do not demonstrate model memory.")
elif catalog["mode"] == "unknown":
    st.warning("Inference mode is unknown; generated output may be synthetic.")
st.markdown(
    '<div class="eyebrow">LIVE INFERENCE CONTROL PLANE</div>',
    unsafe_allow_html=True,
)
st.title("System overview" if page == "Overview" else "Inference playground")
st.caption(
    "A live read on traffic, latency objectives, and serving capacity."
    if page == "Overview"
    else "Send a prompt, choose an output limit, and inspect the streamed response."
)
if "run" not in st.session_state:
    st.session_state.run = None

if page == "Playground":
    left, right = st.columns([1.1, 1], gap="large")
    with left, st.container(border=True):
        st.subheader("Request playground")
        st.caption("Chat completions stream from the configured model.")
        model = st.selectbox("Model", [m["id"] for m in catalog["models"]])
        prompt = st.text_area("Prompt", "Explain how distributed systems coordinate independent workers.",
                              height=180, key="playground_prompt")
        a, b, c, d = st.columns(4)
        max_output = next(m["max_output_tokens"] for m in catalog["models"] if m["id"] == model)
        maximum = a.number_input("Max output tokens", 1, max_output, min(512, max_output))
        temperature = b.number_input("Temperature", 0.0, 2.0, 0.7, step=0.1)
        ttft = c.number_input("TTFT target · ms", 1, 300000, 500)
        tpot = d.number_input("TPOT target · ms", 1, 30000, 50)
        conversation_id = None
        conversation_available = True
        transcript = None
        current_run = st.session_state.run
        active = current_run is not None and current_run["status"] in ("queued", "executing")
        if api_key:
            cursor = st.session_state.get("conversation_before")
            conversation_page = {}
            selected_conversation = st.session_state.get("playground_conversation")
            conversations = {}
            try:
                conversation_page = get(
                    "/v1/conversations", api_key,
                    params={
                        "limit": 50,
                        **({"before": cursor} if cursor else {}),
                        **({"include": selected_conversation} if selected_conversation else {}),
                    },
                )
                conversations = {item["id"]: item for item in conversation_page["items"]}
                if selected_conversation and selected_conversation not in conversations:
                    conversations[selected_conversation] = conversation_page["selected"]
            except httpx.HTTPStatusError as exc:
                st.error(api_error(exc.response))
                conversation_available = False
            except (httpx.HTTPError, ValueError, KeyError):
                st.error("Conversations are unavailable. Check the key and service, then retry.")
                conversation_available = False
            if selected_conversation and selected_conversation not in conversations:
                conversations[selected_conversation] = {}
            labels = {cid: conversation_label(item) for cid, item in conversations.items()}
            labels = {
                cid: f"{label} · {cid}" if list(labels.values()).count(label) > 1 else label
                for cid, label in labels.items()
            }
            options = [None, *conversations]
            signature = tuple((cid, labels[cid]) for cid in conversations)
            widget_key = "conversation_picker_" + hashlib.sha256(repr(signature).encode()).hexdigest()
            st.session_state[widget_key] = selected_conversation if selected_conversation in options else None
            conversation_id = st.selectbox(
                "Conversation",
                options,
                format_func=lambda value: "New conversation" if value is None else labels[value],
                key=widget_key,
                on_change=select_conversation,
                args=(widget_key,),
                disabled=active or not conversation_available,
            )
            st.button("Start new conversation", on_click=new_conversation, disabled=active)
            if conversation_available and conversation_page.get("next_before"):
                if st.button("Older conversations", disabled=active):
                    st.session_state["conversation_before"] = conversation_page["next_before"]
                    st.rerun()
            if cursor:
                if st.button("Newest conversations", disabled=active):
                    st.session_state.pop("conversation_before", None)
                    st.rerun()
            if conversation_id and conversation_available:
                try:
                    transcript = get(f"/v1/conversations/{conversation_id}", api_key)
                    if not isinstance(transcript, dict) or not isinstance(transcript.get("turns"), list) or any(
                        not isinstance(turn, dict)
                        or not {"request_id", "user_message", "assistant_message", "status"} <= turn.keys()
                        for turn in transcript["turns"]
                    ):
                        raise ValueError("Invalid conversation response")
                except httpx.HTTPStatusError as exc:
                    st.error(api_error(exc.response))
                    conversation_available = False
                    transcript = None
                except (httpx.HTTPError, ValueError, KeyError):
                    st.error("Conversation is unavailable. Check the key and service, then retry.")
                    conversation_available = False
                    transcript = None
        if st.button("▶ Run inference", type="primary", use_container_width=True,
                     disabled=not conversation_available):
            previous = st.session_state.run
            if previous and previous["status"] in ("queued", "executing"):
                st.warning("Cancel or finish the current request first.")
            elif not prompt.strip():
                st.error("Enter a prompt.")
            else:
                rid = uuid.uuid4().hex
                events, stop = queue.Queue(), threading.Event()
                run = {
                    "id": rid, "events": events, "stop": stop, "status": "queued",
                    "text": "", "trace": None, "error": None, "conversation_id": conversation_id,
                    "prompt": prompt, "connection": {"lock": threading.Lock(), "response": None},
                }
                st.session_state.run = run
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": maximum,
                    "temperature": temperature,
                    "stream": True,
                    "slo": {"ttft_ms": ttft, "tpot_ms": tpot},
                    "include_routing_metadata": True,
                }
                if conversation_id:
                    payload["conversation_id"] = conversation_id
                threading.Thread(
                    target=stream_request,
                    args=(payload, rid, events, stop, api_key, run["connection"]),
                    daemon=True,
                ).start()

    @st.fragment(run_every="500ms")
    def live_result():
        run = st.session_state.run
        refresh = False
        while run is not None and not run["events"].empty():
            event, data = run["events"].get_nowait()
            if run["stop"].is_set():
                continue
            if event == "accepted":
                run.update(id=data["id"], conversation_id=data.get("conversation_id") or run.get("conversation_id"))
                if run["conversation_id"] and run["conversation_id"] != conversation_id:
                    st.session_state["pending_conversation"] = run["conversation_id"]
                    refresh = True
            elif event in ("metadata", "routing"):
                run.update(trace=data, status="executing")
            elif event == "running":
                run["status"] = "executing"
            elif event == "token":
                run["text"] += data["text"]
            elif event == "complete":
                run["status"] = "completed"
                refresh = bool(run.get("conversation_id"))
            elif event == "error":
                run.update(error=data["message"], status="failed")
                refresh = bool(run.get("conversation_id"))
            elif event == "closed" and run["status"] in ("queued", "executing"):
                run.update(error="Stream ended before completion", status="failed")
                refresh = bool(run.get("conversation_id"))
        if refresh:
            st.rerun()

        st.subheader("Conversation")
        if conversation_id and conversation_available:
            st.caption(f"Active conversation {conversation_id}")
        show_run = run is not None and conversation_available and (
            not api_key or run.get("conversation_id") in (None, conversation_id)
        )
        with st.container(height=480, border=True):
            turns = transcript["turns"] if transcript is not None else []
            matched_run = False
            for turn in turns:
                is_live = show_run and turn["request_id"] == run["id"]
                matched_run = matched_run or is_live
                with st.container(border=True):
                    st.markdown("**You**")
                    st.text(turn["user_message"])
                    st.markdown("**Assistant**")
                    if is_live and run["status"] in ("queued", "executing"):
                        st.text(run["text"] or "Waiting for an available replica…")
                    elif turn["assistant_message"] is not None:
                        st.text(turn["assistant_message"])
                    else:
                        st.caption(f"Turn {turn['status']}")
            if show_run and not matched_run:
                with st.container(border=True):
                    if run.get("prompt") is not None:
                        st.markdown("**You**")
                        st.text(run["prompt"])
                    st.markdown("**Assistant**")
                    st.text(run["text"] or (
                        "Waiting for an available replica…" if run["status"] in ("queued", "executing")
                        else "No response generated."
                    ))
            elif not turns:
                st.caption(
                    "No messages yet. Submit a prompt to start a conversation."
                    if conversation_available else "Conversation unavailable."
                )

        if not show_run:
            return
        st.caption(run["status"].upper())
        if run["status"] in ("queued", "executing"):
            if st.button("Cancel request", key="cancel_request"):
                if api_key:
                    try:
                        cancelled = httpx.post(
                            API + f"/v1/requests/{run['id']}/cancel",
                            headers={"Authorization": f"Bearer {api_key}"},
                            timeout=5,
                        )
                        if not cancelled.is_success:
                            st.error(api_error(cancelled))
                        else:
                            close_stream(run)
                            run.update(status="cancelled")
                            st.rerun()
                    except httpx.HTTPError:
                        st.error("Could not reach the request service.")
                else:
                    close_stream(run)
                    run.update(status="cancelled")
                    st.rerun()
        if run["error"]:
            st.error(run["error"])
        if run["trace"]:
            render_trace(run["trace"])
    with right, st.container(border=True):
        live_result()
else:
    @st.fragment(run_every="2s")
    def overview_page():
        try:
            snapshot = get("/v1/dashboard")
        except (httpx.HTTPError, ValueError):
            st.warning("Overview temporarily unavailable; retrying.")
            return
        admin_snapshot = None
        if admin_key.strip():
            try:
                admin_snapshot = get("/v1/admin/dashboard", admin_key.strip())
            except httpx.HTTPStatusError as exc:
                st.error(f"Admin dashboard: {api_error(exc.response)}")
            except (httpx.HTTPError, ValueError):
                st.error("Admin dashboard is unavailable.")

        metrics = snapshot["metrics"]
        replicas = snapshot.get("replicas", [])
        events = snapshot.get("events", [])
        ready = metrics.get("ready_replicas", 0)
        pending = metrics.get("pending_replicas", 0)
        warning = snapshot.get("warning")
        status, status_class = (
            ("DEGRADED", "status-degraded") if warning else
            ("WAITING FOR WORKERS", "status-waiting") if ready == 0 else
            ("OPERATIONAL", "status-healthy")
        )
        st.markdown(
            f'<span class="status-pill {status_class}">● {status}</span>'
            f' &nbsp; <span style="color:#708198">Allocation · {snapshot.get("allocation_backend", "unknown")}</span>',
            unsafe_allow_html=True,
        )
        if warning:
            st.warning(warning)
        elif ready == 0:
            st.info("The gateway is connected, but no ready worker is available yet.")

        slo = metrics.get("slo_attainment")
        cards = st.columns(5)
        cards[0].metric("Req / sec", f"{metrics.get('request_rate', 0):.2f}")
        cards[1].metric("SLO", "—" if slo is None else f"{slo:.0%}")
        cards[2].metric("Completed", metrics.get("completed", 0))
        cards[3].metric("Replicas", f"{ready}/{ready + pending}")
        cards[4].metric("Queue", metrics.get("queue_depth", 0))

        latency, fleet = st.columns([1.35, 1], gap="large")
        with latency, st.container(border=True):
            st.subheader("Latency at a glance")
            if admin_snapshot is None:
                st.caption("Enter the admin key to inspect request latency and cache reuse.")
            else:
                completed = [r for r in reversed(admin_snapshot["requests"])
                             if r.get("status") == "completed" and r.get("selected")][-30:]
                if completed:
                    st.line_chart(pd.DataFrame({
                        "Predicted TTFT": [r["selected"]["ttft_ms"] for r in completed],
                        "Observed TTFT": [r.get("actual_ttft_ms") for r in completed],
                    }), color=["#299b89", "#e68a47"])
                    st.caption("Cache reuse · tokens")
                    st.bar_chart(pd.DataFrame({
                        "Predicted reusable": [r["selected"].get("cached_tokens", 0) for r in completed],
                        "Observed cached": [r.get("observed_cached_tokens") or 0 for r in completed],
                    }), color=["#299b89", "#e68a47"], stack=False)
                    st.caption("Local vLLM hits are reported after inference; without a cache lookup they are absent from the prediction.")
                else:
                    st.caption("No completed authenticated requests in the recent trace window.")

        with fleet, st.container(border=True):
            st.subheader("Serving capacity")
            st.caption(f"{len(replicas)} registered · {ready} ready · {pending} pending")
            if replicas:
                st.dataframe(
                    pd.DataFrame([{
                        "Replica": replica.get("id", "—"),
                        "Node": replica.get("node", "—"),
                        "State": replica.get("state", "unknown").title(),
                        "Active": replica.get("active", 0),
                        "Telemetry": "Stale" if replica.get("telemetry_stale") else "Fresh",
                    } for replica in replicas]),
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                st.caption("No workers have registered with the controller.")

        recent, activity = st.columns([1.35, 1], gap="large")
        with recent, st.container(border=True):
            st.subheader("Request history")
            if not api_key:
                st.caption("Enter your user API key in the sidebar to view private request history.")
            else:
                cursor = st.session_state.get("history_before")
                try:
                    history_page = get(
                        "/v1/history", api_key,
                        params={"limit": 10, **({"before": cursor} if cursor else {})},
                    )
                    items = history_page["items"]
                    if not items:
                        st.caption("No requests in this page.")
                    else:
                        by_id = {item["id"]: item for item in items}
                        selected_id = st.selectbox(
                            "Requests",
                            list(by_id),
                            format_func=lambda value: (
                                f"{by_id[value]['status'].upper()} · "
                                f"{by_id[value]['prompt'][:55]}"
                            ),
                        )
                        selected = by_id[selected_id]
                        try:
                            detail = get(f"/v1/requests/{selected_id}", api_key)
                            st.write(f"**Status:** {detail['status']}")
                            st.write(f"**Prompt:** {selected['prompt']}")
                            if detail["result"]:
                                st.write(f"**Response:** {detail['result']['content']}")
                            elif detail["error"]:
                                st.error(detail["error"]["message"])
                            else:
                                st.caption("The request is queued or running; details refresh automatically.")
                            st.caption(
                                f"Request {detail['id']} · model {detail['model']} · "
                                f"attempts {detail['attempts']} · conversation {detail['conversation_id'] or '—'}"
                            )
                            if detail["conversation_id"]:
                                current_run = st.session_state.run
                                if st.button(
                                    "Continue this conversation", key="continue_conversation",
                                    on_click=continue_conversation, args=(detail["conversation_id"],),
                                    disabled=current_run is not None and current_run["status"] in ("queued", "executing"),
                                ):
                                    st.rerun()
                        except httpx.HTTPStatusError as exc:
                            st.error(api_error(exc.response))
                    if history_page.get("next_before"):
                        if st.button("Older requests", key="older_requests"):
                            st.session_state["history_before"] = history_page["next_before"]
                            st.rerun()
                    elif cursor:
                        if st.button("Back to newest", key="newest_requests"):
                            st.session_state.pop("history_before", None)
                            st.rerun()
                except httpx.HTTPStatusError as exc:
                    st.error(api_error(exc.response))
                except (httpx.HTTPError, ValueError, KeyError):
                    st.error("History is unavailable. Check the key and service, then retry.")

        with activity, st.container(border=True):
            st.subheader("Scaling timeline")
            if events:
                for event in events[:30]:
                    when = datetime.fromtimestamp(event["timestamp"]).strftime("%H:%M:%S")
                    st.caption(f"{when} · {event.get('kind', 'event').replace('_', ' ').title()}")
                    st.write(event.get("message", ""))
                    st.caption(event.get("replica_id", "") +
                               (f" · desired {event['desired']}" if "desired" in event else ""))
            else:
                st.caption("Scaling and controller events will appear here.")

        if admin_snapshot is not None:
            with st.container(border=True):
                st.subheader("Request inspection · admin")
                st.caption("Recent authenticated requests only. Prompts and outputs are excluded.")
                traces = admin_snapshot["requests"]
                if traces:
                    by_id = {trace["id"]: trace for trace in traces}
                    selected_id = st.selectbox("Request trace", list(by_id), key="admin_inspect",
                                               format_func=lambda value: value[:12])
                    render_trace(by_id[selected_id])
                else:
                    st.caption("No recent authenticated request traces.")

        st.caption(
            f"Auto-refreshes every 2 seconds · last updated "
            f"{datetime.fromtimestamp(snapshot['timestamp']).strftime('%H:%M:%S')}"
        )

    overview_page()
