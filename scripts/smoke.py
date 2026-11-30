"""Exercise the real local HTTP processes, not ASGI mocks."""
import asyncio
import json
import uuid

import httpx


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
        assert snapshot['requests'][0]['status']=='completed'
        rid = uuid.uuid4().hex
        async def consume():
            try:
                async with client.stream('POST','http://127.0.0.1:8000/v1/infer',json={**body,'max_tokens':500},headers={'X-Request-ID':rid}) as stream:
                    async for _ in stream.aiter_lines():
                        pass
            except httpx.RemoteProtocolError:
                pass  # Cancellation intentionally ends the HTTP stream.
        task = asyncio.create_task(consume())
        await asyncio.sleep(.5)
        response = await client.post(f'http://127.0.0.1:8000/v1/requests/{rid}/cancel')
        assert response.json()['status']=='cancelled'
        await task
        await asyncio.sleep(.3)
        trace = (await client.get(f'http://127.0.0.1:8000/v1/requests/{rid}')).json()
        assert trace['status']=='cancelled'
        telemetry = (await client.get('http://127.0.0.1:8101/telemetry')).json()
        assert telemetry['active']==0
        print(json.dumps({'streaming':'passed','cancellation':'passed','worker_release':'passed','streamlit_health':'passed'}))


if __name__ == '__main__':
    asyncio.run(main())
