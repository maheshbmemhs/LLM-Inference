from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest


def fake_get(url, **kwargs):
    if url.endswith('/v1/models'):
        body = {'mode':'simulation','models':[{'id':'Qwen2.5-1.5B-Instruct','max_output_tokens':1024}]}
    else:
        body = {'mode':'simulation','timestamp':1000,'allocation_backend':'local-simulation',
                'metrics':{'request_rate':0,'queue_depth':0,'ready_replicas':1,'pending_replicas':0,
                           'slo_attainment':1,'completed':1,'rejected':0},
                'replicas':[{'id':'r1','node':'sim-node-1','model':'Qwen','profile':'simulated-gpu',
                             'state':'ready','active':0,'telemetry_stale':False}],
                'events':[]}
        if url.endswith('/v1/admin/dashboard'):
            body['requests'] = []
    return httpx.Response(200,json=body,request=httpx.Request('GET',url))


def test_playground_and_dashboard_render_without_browser():
    with patch('httpx.get',side_effect=fake_get):
        app = AppTest.from_file('ui/app.py', default_timeout=10).run()
        assert not app.exception
        assert app.radio[0].value == 'Overview'
        assert any(header.value == 'Serving capacity' for header in app.subheader)
        assert any(header.value == 'Request history' for header in app.subheader)
        app.radio[0].set_value('Playground').run()
        assert not app.exception
        assert app.selectbox[0].value == 'Qwen2.5-1.5B-Instruct'
        assert any('SIMULATION' in info.value for info in app.info)
        app.radio[0].set_value('Overview').run()
        assert not app.exception
        assert any(header.value == 'Serving capacity' for header in app.subheader)


def test_slo_inputs_and_admin_dashboard_visibility():
    with patch('httpx.get', side_effect=fake_get):
        app = AppTest.from_file('ui/app.py', default_timeout=10).run()
        assert not any('Request inspection · admin' == header.value for header in app.subheader)
        next(field for field in app.text_input if field.label == 'Admin API key').set_value('admin-key').run()
        assert any('Request inspection · admin' == header.value for header in app.subheader)
        app.radio[0].set_value('Playground').run()
        labels = {widget.label for widget in app.number_input}
        assert {'TTFT target · ms', 'TPOT target · ms', 'Max output tokens'} <= labels


def test_blank_prompt_validation():
    with patch('httpx.get',side_effect=fake_get):
        app = AppTest.from_file('ui/app.py', default_timeout=10).run()
        app.radio[0].set_value('Playground').run()
        app.text_area[0].set_value(' ')
        app.button[0].click().run()
        assert not app.exception
        assert any('Enter a prompt' in error.value for error in app.error)


def test_streamed_result_can_be_cancelled_by_anonymous_disconnect():
    import queue
    import threading
    with patch('httpx.get', side_effect=fake_get):
        app = AppTest.from_file('ui/app.py', default_timeout=10).run()
        app.radio[0].set_value('Playground').run()
        events = queue.Queue()
        events.put(('metadata', {'id':'request123456', 'status':'executing'}))
        events.put(('token', {'text':'Real streamed output'}))
        stop = threading.Event()
        app.session_state['run'] = {'id':'request123456', 'events':events, 'stop':stop,
                                    'status':'queued', 'text':'', 'trace':None, 'error':None}
        app.run()
        assert not app.exception
        assert any('Real streamed output' in value.value for value in app.text)
        cancel_button = next(button for button in app.button if 'Cancel request' in button.label)
        with patch('httpx.post') as cancel:
            cancel_button.click().run()
        assert not cancel.called
        assert stop.is_set()
        assert app.session_state['run']['status'] == 'cancelled'


def test_stream_error_is_visible():
    import queue
    import threading
    with patch('httpx.get', side_effect=fake_get):
        app = AppTest.from_file('ui/app.py', default_timeout=10).run()
        app.radio[0].set_value('Playground').run()
        events = queue.Queue()
        events.put(('error', {'message':'No worker available before queue timeout'}))
        app.session_state['run'] = {'id':'request123456', 'events':events, 'stop':threading.Event(),
                                    'status':'queued', 'text':'', 'trace':None, 'error':None}
        app.run()
        assert not app.exception
        assert any('No worker available' in error.value for error in app.error)
        assert app.session_state['run']['status'] == 'failed'


def test_openai_stream_completion_does_not_render_as_routing_trace():
    import queue
    import threading
    with patch('httpx.get', side_effect=fake_get):
        app = AppTest.from_file('ui/app.py', default_timeout=10).run()
        app.radio[0].set_value('Playground').run()
        events = queue.Queue()
        events.put(('token', {'text': 'answer'}))
        events.put(('complete', {}))
        events.put(('closed', {}))
        app.session_state['run'] = {'id': 'request123456', 'events': events, 'stop': threading.Event(),
                                    'status': 'queued', 'text': '', 'trace': None, 'error': None}
        app.run()
        assert not app.exception
        assert app.session_state['run']['status'] == 'completed'
        assert any('answer' in value.value for value in app.text)


def test_history_continues_conversation_outside_first_page():
    def get_with_history(url, **kwargs):
        request = httpx.Request("GET", url)
        if url.endswith("/v1/conversations"):
            body = {"items": [], "next_before": None}
            if kwargs.get("params", {}).get("include"):
                body["selected"] = {
                    "id": "conversation-1", "preview": "hello", "updated_at": "2026-01-01T00:00:00Z",
                }
            return httpx.Response(200, json=body, request=request)
        if url.endswith("/v1/history"):
            if kwargs.get("params", {}).get("limit") == 50:
                return httpx.Response(200, json={"items": [], "next_before": None}, request=request)
            return httpx.Response(200, json={"items": [{
                "id": "request-1", "status": "completed", "prompt": "hello",
                "conversation_id": "conversation-1",
            }], "next_before": None}, request=request)
        if url.endswith("/v1/requests/request-1"):
            return httpx.Response(200, json={
                "id": "request-1", "status": "completed", "result": {"content": "answer"},
                "error": None, "model": "model", "attempts": 1, "conversation_id": "conversation-1",
            }, request=request)
        if url.endswith("/v1/conversations/conversation-1"):
            return httpx.Response(200, json={"id": "conversation-1", "turns": [
                {"request_id": "request-1", "user_message": "hello",
                 "assistant_message": "answer", "status": "completed"},
                {"request_id": "request-2", "user_message": "second question",
                 "assistant_message": "<script>not executable</script>", "status": "completed"},
            ]}, request=request)
        return fake_get(url, **kwargs)

    with patch("httpx.get", side_effect=get_with_history):
        app = AppTest.from_file("ui/app.py", default_timeout=10).run()
        next(field for field in app.text_input if field.label == "User API key").set_value("test-key").run()
        next(button for button in app.button if button.label == "Continue this conversation").click().run()
        assert not app.exception
        assert app.radio[0].value == "Playground"
        picker = next(box for box in app.selectbox if box.label == "Conversation")
        assert picker.value == "conversation-1"
        assert "hello · 2026-01-01T00:00:00Z" in picker.options
        panel = next(block for block in app.get("vertical") if block.proto.vertical.height == 480)
        pairs = [block for block in panel.get("vertical") if block is not panel]
        assert len(pairs) == 2
        assert [[text.value for text in pair.get("text")] for pair in pairs] == [
            ["hello", "answer"], ["second question", "<script>not executable</script>"],
        ]
        assert [[item.value for item in pair.get("markdown")] for pair in pairs] == [
            ["**You**", "**Assistant**"], ["**You**", "**Assistant**"],
        ]
        assert app.text_area[0].label == "Prompt"


def test_playground_continues_then_starts_new_conversation():
    import time
    from contextlib import contextmanager

    sent = []
    saved = {
        "old": [{"request_id": "r1", "user_message": "old question",
                 "assistant_message": "old answer", "status": "completed"}],
        "new": [],
    }

    def get_conversations(url, **kwargs):
        request = httpx.Request("GET", url)
        if url.endswith("/v1/conversations"):
            return httpx.Response(200, json={
                "items": [
                    {"id": "old", "preview": "old question", "updated_at": "2026-01-02T00:00:00Z"},
                    {"id": "new", "preview": None, "updated_at": "2026-01-01T00:00:00Z"},
                ], "next_before": None,
            }, request=request)
        if "/v1/conversations/" in url:
            cid = url.rsplit("/", 1)[-1]
            return httpx.Response(200, json={"id": cid, "turns": saved[cid]}, request=request)
        if url.endswith("/v1/history"):
            return httpx.Response(200, json={"items": [], "next_before": None}, request=request)
        return fake_get(url, **kwargs)

    @contextmanager
    def stream(_client, method, url, **kwargs):
        sent.append(kwargs["json"])
        cid = kwargs["json"].get("conversation_id", "new")
        rid = kwargs["headers"]["X-Request-ID"]
        saved[cid].append({"request_id": rid, "user_message": kwargs["json"]["messages"][0]["content"],
                           "assistant_message": "persisted response", "status": "completed"})
        yield httpx.Response(200, headers={"x-conversation-id": cid, "x-request-id": rid},
                             text='data: {"choices":[{"delta":{"content":"response"}}]}\n\ndata: [DONE]\n\n',
                             request=httpx.Request(method, url))

    def wait_for_run(app):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            time.sleep(.02)
            app.run()
            if app.session_state["run"]["status"] == "completed":
                return
        raise AssertionError("stream did not complete")

    with patch("httpx.get", side_effect=get_conversations), patch("httpx.Client.stream", stream):
        app = AppTest.from_file("ui/app.py", default_timeout=10).run()
        next(field for field in app.text_input if field.label == "User API key").set_value("key-a").run()
        app.radio[0].set_value("Playground").run()
        picker = next(box for box in app.selectbox if box.label == "Conversation")
        assert "old question · 2026-01-02T00:00:00Z" in picker.options
        assert "Untitled conversation · 2026-01-01T00:00:00Z" in picker.options
        next(box for box in app.selectbox if box.label == "Conversation").set_value("old").run()
        assert any(item.value == "old question" for item in app.text)
        assert any(item.value == "old answer" for item in app.text)
        app.text_area[0].set_value("next question").run()
        next(button for button in app.button if "Run inference" in button.label).click().run()
        wait_for_run(app)
        assert sent[-1]["conversation_id"] == "old"
        panel = next(block for block in app.get("vertical") if block.proto.vertical.height == 480)
        assert [item.value for item in panel.get("text")] == [
            "old question", "old answer", "next question", "persisted response",
        ]
        assert not any(item.value == "response" for item in panel.get("text"))
        app.text_area[0].set_value("discard this draft").run()
        next(button for button in app.button if button.label == "Start new conversation").click().run()
        assert app.session_state["run"] is None
        assert next(box for box in app.selectbox if box.label == "Conversation").value is None
        assert app.text_area[0].value == ""
        assert not any(item.value in ("old answer", "response") for item in app.text)
        app.text_area[0].set_value("new question").run()
        next(button for button in app.button if "Run inference" in button.label).click().run()
        wait_for_run(app)
        assert "conversation_id" not in sent[-1]
        assert next(box for box in app.selectbox if box.label == "Conversation").value == "new"
        next(button for button in app.button if "Run inference" in button.label).click().run()
        wait_for_run(app)
        assert sent[-1]["conversation_id"] == "new"
        assert not app.exception


def test_playground_pages_conversations_and_clears_state_on_key_change():
    import queue
    import threading

    def get_conversations(url, **kwargs):
        request = httpx.Request("GET", url)
        key = (kwargs.get("headers") or {}).get("Authorization")
        if url.endswith("/v1/history"):
            return httpx.Response(200, json={"items": [], "next_before": None}, request=request)
        if url.endswith("/v1/conversations"):
            if key == "Bearer key-b":
                data = {"items": [{"id": "b"}], "next_before": None}
            elif kwargs.get("params", {}).get("before"):
                data = {"items": [{"id": "old"}], "next_before": None}
            else:
                data = {"items": [{"id": "recent"}], "next_before": "recent"}
            included = kwargs.get("params", {}).get("include")
            if included:
                data["selected"] = {
                    "id": included, "preview": "private question", "updated_at": "2026-01-01T00:00:00Z",
                }
            return httpx.Response(200, json=data, request=request)
        if "/v1/conversations/" in url:
            cid = url.rsplit("/", 1)[-1]
            assert key == "Bearer key-a"
            return httpx.Response(200, json={"id": cid, "turns": [{
                "request_id": "r", "user_message": "private question",
                "assistant_message": "private answer", "status": "completed",
            }]}, request=request)
        return fake_get(url, **kwargs)

    with patch("httpx.get", side_effect=get_conversations):
        app = AppTest.from_file("ui/app.py", default_timeout=10).run()
        key = next(field for field in app.text_input if field.label == "User API key")
        key.set_value("key-a").run()
        app.radio[0].set_value("Playground").run()
        next(button for button in app.button if button.label == "Older conversations").click().run()
        next(box for box in app.selectbox if box.label == "Conversation").set_value("old").run()
        assert any(item.value == "private answer" for item in app.text)
        next(button for button in app.button if button.label == "Newest conversations").click().run()
        assert next(box for box in app.selectbox if box.label == "Conversation").value == "old"
        assert any(item.value == "private answer" for item in app.text)
        app.text_area[0].set_value("private draft").run()
        stop = threading.Event()
        app.session_state["run"] = {
            "id": "r", "events": queue.Queue(), "stop": stop, "status": "executing",
            "text": "private streamed response", "trace": None, "error": None,
            "conversation_id": "old",
        }
        next(field for field in app.text_input if field.label == "User API key").set_value("key-b").run()
        assert not app.exception
        assert next(box for box in app.selectbox if box.label == "Conversation").value is None
        assert not any("private" in item.value for item in app.text)
        assert "private" not in app.text_area[0].value
        assert app.session_state["run"] is None
        assert stop.is_set()
        assert "conversation_before" not in app.session_state


def test_streamed_turn_is_rendered_in_the_transcript_and_refreshed():
    import queue
    import threading

    turns = [
        {"request_id": "old-request", "user_message": "old prompt",
         "assistant_message": "old answer", "status": "completed"},
        {"request_id": "live-request", "user_message": "live prompt",
         "assistant_message": None, "status": "running"},
    ]

    def get_conversations(url, **kwargs):
        request = httpx.Request("GET", url)
        if url.endswith("/v1/history"):
            return httpx.Response(200, json={"items": [], "next_before": None}, request=request)
        if url.endswith("/v1/conversations"):
            return httpx.Response(200, json={"items": [{
                "id": "chat", "preview": "old prompt", "updated_at": "2026-01-01T00:00:00Z",
            }], "next_before": None}, request=request)
        if url.endswith("/v1/conversations/chat"):
            return httpx.Response(200, json={"id": "chat", "turns": turns}, request=request)
        return fake_get(url, **kwargs)

    with patch("httpx.get", side_effect=get_conversations):
        app = AppTest.from_file("ui/app.py", default_timeout=10).run()
        next(field for field in app.text_input if field.label == "User API key").set_value("key").run()
        app.radio[0].set_value("Playground").run()
        next(box for box in app.selectbox if box.label == "Conversation").set_value("chat").run()
        events = queue.Queue()
        events.put(("token", {"text": "partial answer"}))
        app.session_state["run"] = {
            "id": "live-request", "events": events, "stop": threading.Event(),
            "status": "executing", "text": "", "trace": None, "error": None,
            "conversation_id": "chat", "prompt": "live prompt",
        }
        app.run()
        panel = next(block for block in app.get("vertical") if block.proto.vertical.height == 480)
        assert [item.value for item in panel.get("text")] == [
            "old prompt", "old answer", "live prompt", "partial answer",
        ]
        assert app.text_area[0].label == "Prompt"
        turns[-1].update(status="completed", assistant_message="saved answer")
        events.put(("complete", {}))
        app.run()
        panel = next(block for block in app.get("vertical") if block.proto.vertical.height == 480)
        assert [item.value for item in panel.get("text")] == [
            "old prompt", "old answer", "live prompt", "saved answer",
        ]
        assert not app.exception


def test_unavailable_selected_conversation_does_not_show_stale_transcript():
    unavailable = None

    def get_conversations(url, **kwargs):
        request = httpx.Request("GET", url)
        if url.endswith("/v1/history"):
            return httpx.Response(200, json={"items": [], "next_before": None}, request=request)
        if url.endswith("/v1/conversations"):
            return httpx.Response(200, json={"items": [{"id": "chat"}], "next_before": None}, request=request)
        if url.endswith("/v1/conversations/chat"):
            if unavailable == "missing":
                return httpx.Response(404, json={"error": {"message": "Conversation not found"}}, request=request)
            if unavailable == "malformed":
                return httpx.Response(200, json={"id": "chat"}, request=request)
            return httpx.Response(200, json={"id": "chat", "turns": [{
                "request_id": "r", "user_message": "private",
                "assistant_message": "private answer", "status": "completed",
            }]}, request=request)
        return fake_get(url, **kwargs)

    with patch("httpx.get", side_effect=get_conversations):
        app = AppTest.from_file("ui/app.py", default_timeout=10).run()
        next(field for field in app.text_input if field.label == "User API key").set_value("key").run()
        app.radio[0].set_value("Playground").run()
        next(box for box in app.selectbox if box.label == "Conversation").set_value("chat").run()
        assert any(item.value == "private answer" for item in app.text)
        unavailable = "missing"
        app.run()
        assert not app.exception
        assert any("Conversation not found" in error.value for error in app.error)
        assert not any("private" in item.value for item in app.text)
        assert next(button for button in app.button if "Run inference" in button.label).disabled
        unavailable = "malformed"
        app.run()
        assert not app.exception
        assert any("Conversation is unavailable" in error.value for error in app.error)
        assert not any("private" in item.value for item in app.text)


def test_unavailable_gateway_produces_ui_error(monkeypatch):
    import socket
    import time

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setenv("GATEWAY_URL", f"http://127.0.0.1:{port}")
    with patch("httpx.get", side_effect=fake_get):
        app = AppTest.from_file("ui/app.py", default_timeout=10).run()
        app.radio[0].set_value("Playground").run()
        next(button for button in app.button if "Run inference" in button.label).click().run()
        deadline = time.monotonic() + 5
        while app.session_state["run"]["status"] != "failed" and time.monotonic() < deadline:
            time.sleep(.05)
            app.run()
        assert not app.exception
        assert app.session_state["run"]["status"] == "failed"
        assert app.error
