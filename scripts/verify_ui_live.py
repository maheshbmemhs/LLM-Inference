"""Exercise the Streamlit playground against an already-running real gateway."""
import json
import time
from streamlit.testing.v1 import AppTest

app = AppTest.from_file('ui/app.py', default_timeout=15).run()
assert not app.exception
assert any('REAL GPU INFERENCE' in info.value for info in app.info)
app.text_area[0].set_value('What is 2 + 2? Answer with just the number.')
app.number_input[0].set_value(8)
next(button for button in app.button if 'Run inference' in button.label).click().run()
for _ in range(100):
    time.sleep(.1)
    app.run()
    assert not app.exception
    if app.session_state['run']['status'] not in ('queued','executing'):
        break
result=app.session_state['run']
assert result['status']=='completed', result.get('error')
assert result['text'].strip()=='4', result['text']
assert result['trace']['mode']=='gpu'
assert result['trace']['selected']['calibration_source']=='measured'
app.radio[0].set_value('Dashboard').run()
assert not app.exception
assert any(header.value=='Replica fleet' for header in app.subheader)
print(json.dumps({'ui':'Streamlit AppTest against live GPU backend','output':result['text'],
                  'calibration':result['trace']['selected']['calibration_source'],'dashboard':'rendered'}))
