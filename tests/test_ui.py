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


def test_blank_prompt_validation():
    with patch('httpx.get',side_effect=fake_get):
        app = AppTest.from_file('ui/app.py', default_timeout=10).run()
        app.radio[0].set_value('Playground').run()
        app.text_area[0].set_value(' ')
        app.button[0].click().run()
        assert not app.exception
        assert any('Enter a prompt' in error.value for error in app.error)


def test_streamed_result_disables_unauthenticated_cancellation():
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
        assert not any('Cancel request' in button.label for button in app.button)
        assert any('Cancellation requires authentication' in caption.value for caption in app.caption)
        with patch('httpx.post') as cancel:
            app.run()
        assert not cancel.called
        assert not stop.is_set()
        assert app.session_state['run']['status'] == 'executing'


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
            return httpx.Response(200, json={"items": [], "next_before": None}, request=request)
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
            return httpx.Response(200, json={"id": "conversation-1", "turns": []}, request=request)
        return fake_get(url, **kwargs)

    with patch("httpx.get", side_effect=get_with_history):
        app = AppTest.from_file("ui/app.py", default_timeout=10).run()
        next(field for field in app.text_input if field.label == "User API key").set_value("test-key").run()
        next(button for button in app.button if button.label == "Continue this conversation").click().run()
        assert not app.exception
        assert app.radio[0].value == "Playground"
        assert next(box for box in app.selectbox if box.label == "Conversation").value == "conversation-1"


def test_playground_continues_then_starts_new_conversation():
    import time
    from contextlib import contextmanager

    sent = []

    def get_conversations(url, **kwargs):
        request = httpx.Request("GET", url)
        if url.endswith("/v1/conversations"):
            return httpx.Response(200, json={
                "items": [{"id": "old"}, {"id": "new"}], "next_before": None,
            }, request=request)
        if url.endswith("/v1/conversations/old"):
            return httpx.Response(200, json={"id": "old", "turns": [{
                "request_id": "r1", "user_message": "old question",
                "assistant_message": "old answer", "status": "completed",
            }]}, request=request)
        if url.endswith("/v1/conversations/new"):
            return httpx.Response(200, json={"id": "new", "turns": []}, request=request)
        if url.endswith("/v1/history"):
            return httpx.Response(200, json={"items": [], "next_before": None}, request=request)
        return fake_get(url, **kwargs)

    @contextmanager
    def stream(_client, method, url, **kwargs):
        sent.append(kwargs["json"])
        cid = kwargs["json"].get("conversation_id", "new")
        yield httpx.Response(200, headers={"x-conversation-id": cid},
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
        next(box for box in app.selectbox if box.label == "Conversation").set_value("old").run()
        assert any(item.value == "old question" for item in app.text)
        assert any(item.value == "old answer" for item in app.text)
        next(button for button in app.button if "Run inference" in button.label).click().run()
        wait_for_run(app)
        assert sent[-1]["conversation_id"] == "old"
        next(button for button in app.button if button.label == "Start new conversation").click().run()
        assert app.session_state["run"] is None
        assert next(box for box in app.selectbox if box.label == "Conversation").value is None
        assert not any(item.value in ("old answer", "response") for item in app.text)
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
