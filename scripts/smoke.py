"""Exercise the real local HTTP processes, not ASGI mocks."""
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
    async with httpx.AsyncClient(timeout=40) as client:
        for port, path in [(8501,'/_stcore/health'),(8000,'/health'),(8200,'/health')]:
            (await client.get(f'http://127.0.0.1:{port}{path}')).raise_for_status()
        body = {'model':'Qwen2.5-1.5B-Instruct','prompt':'distributed systems '*64,'max_tokens':4,
                'slo':{'ttft_ms':500,'tpot_ms':50}}
        response = await client.post('http://127.0.0.1:8000/v1/infer',json=body)
        response.raise_for_status()
        assert 'event: complete' in response.text
        snapshot = (await client.get('http://127.0.0.1:8000/v1/dashboard')).json()
        assert 'requests' not in snapshot
        assert response.headers['x-request-id'] not in json.dumps(snapshot)
        results = {'streaming':'passed','dashboard_privacy':'passed','streamlit_health':'passed'}
        headers = configured_auth_headers()
        if headers:
            rid = uuid.uuid4().hex
            request_headers = {**headers, 'X-Request-ID': rid}

            async def consume():
                try:
                    async with client.stream('POST','http://127.0.0.1:8000/v1/infer',
                                             json={**body,'max_tokens':500},headers=request_headers) as stream:
                        async for _ in stream.aiter_lines():
                            pass
                except httpx.RemoteProtocolError:
                    pass  # Cancellation intentionally ends the HTTP stream.

            task = asyncio.create_task(consume())
            await asyncio.sleep(.5)
            cancelled = await client.post(f'http://127.0.0.1:8000/v1/requests/{rid}/cancel', headers=headers)
            assert cancelled.json()['status']=='cancelled'
            await task
            await asyncio.sleep(.3)
            trace = (await client.get(f'http://127.0.0.1:8000/v1/requests/{rid}', headers=headers)).json()
            assert trace['status']=='cancelled'
            telemetry = (await client.get('http://127.0.0.1:8101/telemetry')).json()
            assert telemetry['active']==0
            results.update(cancellation='passed', worker_release='passed')
        else:
            results['cancellation'] = 'skipped (no API key configured)'
        print(json.dumps(results))


if __name__ == '__main__':
    asyncio.run(main())
