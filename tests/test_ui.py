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
