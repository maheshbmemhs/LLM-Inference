"""Check real gateway output, CUDA worker presence, cancellation and queued requests."""
import asyncio
import json
import os
import uuid

import httpx


def configured_auth_headers():
    raw_keys = os.getenv('INFERENCE_API_KEYS')
    if not raw_keys:
        return {}
    users = json.loads(raw_keys)
    if not isinstance(users, dict) or any(not isinstance(key, str) or not key for key in users.values()):
        raise RuntimeError('INFERENCE_API_KEYS must map user names to non-empty keys')
    api_key = next(iter(users.values()), None)
    return {'Authorization': f'Bearer {api_key}'} if api_key else {}


async def main():
    async with httpx.AsyncClient(timeout=120) as client:
        models=(await client.get('http://127.0.0.1:8000/v1/models')).json()
        assert models['mode']=='gpu', 'Refusing to validate simulation as real inference'
        for _ in range(120):
            snapshot=(await client.get('http://127.0.0.1:8000/v1/dashboard')).json()
            if snapshot['metrics']['ready_replicas']==1:
                break
            await asyncio.sleep(1)
        else:
            raise RuntimeError('GPU replica never became ready')
        body={'model':'Qwen2.5-1.5B-Instruct','prompt':'What is 2 + 2? Answer with just the number.',
              'max_tokens':32,'slo':{'ttft_ms':500,'tpot_ms':50}}
        async def infer(payload):
            text=''; trace=None; event=''
            async with client.stream('POST','http://127.0.0.1:8000/v1/infer',json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith('event: '):
                        event=line[7:]
                    elif line.startswith('data: '):
                        item=json.loads(line[6:])
                        if event=='token': text+=item['text']
                        if event=='complete': trace=item
                        if event=='error': raise RuntimeError(item)
            assert trace and trace['mode']=='gpu' and text.strip()
            assert 'simulated inference response' not in text
            return {'output':text,'ttft_ms':trace['actual_ttft_ms'],'tpot_ms':trace['actual_tpot_ms'],
                    'tokens':trace['completion_tokens'],'cached_tokens':trace.get('observed_cached_tokens'),
                    'calibration_source':trace['selected']['calibration_source']}
        answers=await asyncio.gather(infer(body),infer({**body,'prompt':'Explain distributed systems in one sentence.'}))
        assert '4' in answers[0]['output']
        print(json.dumps({'mode':'gpu','concurrent_requests':answers,'replicas':len(snapshot['replicas'])},indent=2))
        headers = configured_auth_headers()
        if headers:
            rid=uuid.uuid4().hex
            async def long_request():
                try:
                    async with client.stream('POST','http://127.0.0.1:8000/v1/infer',
                                             json={**body,'prompt':'Write a detailed essay on distributed systems.','max_tokens':512},
                                             headers={**headers, 'X-Request-ID':rid}) as response:
                        async for _ in response.aiter_lines(): pass
                except httpx.RemoteProtocolError:
                    pass
            running=asyncio.create_task(long_request())
            await asyncio.sleep(.4)
            (await client.post(f'http://127.0.0.1:8000/v1/requests/{rid}/cancel', headers=headers)).raise_for_status()
            await running
            await asyncio.sleep(.5)
            trace = (await client.get(f'http://127.0.0.1:8000/v1/requests/{rid}', headers=headers)).json()
            assert trace['status']=='cancelled'
            assert (await client.get('http://127.0.0.1:8101/telemetry')).json()['active']==0
            print('Authenticated GPU cancellation released the worker slot.')
        else:
            print('GPU cancellation check skipped (no API key configured).')
        cache_body={**body,'prompt':'Systems coordinate with messages. '*80+' Summarize in one sentence.','max_tokens':16}
        cold=await infer(cache_body)
        warm=await infer(cache_body)
        assert (warm['cached_tokens'] or 0) >= 16, 'Engine did not confirm local prefix reuse'
        print(json.dumps({'local_cache_repeat':{'first':cold,'second':warm}},indent=2))


if __name__=='__main__':
    asyncio.run(main())
