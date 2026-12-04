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
