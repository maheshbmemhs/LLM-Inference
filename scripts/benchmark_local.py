"""Measure isolated vLLM prefill/decode; run only with no other inference traffic.

Uses vLLM's prefill histogram, not client TTFT, for prefill calibration.
Each trial uses a unique prefix and verifies zero cached tokens.
"""
import argparse
import asyncio
import json
import statistics
import time
import uuid
from pathlib import Path

import httpx
from prometheus_client.parser import text_string_to_metric_families

from inference.settings import catalog, model_path


async def prefill_counters(client, url):
    response = await client.get(url + '/metrics')
    response.raise_for_status()
    found = {}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.name in ('vllm:request_prefill_time_seconds_sum', 'vllm:request_prefill_time_seconds_count', 'vllm:prefix_cache_hits_total'):
                found[sample.name] = found.get(sample.name, 0) + sample.value
    if len(found) != 3:
        raise RuntimeError('Engine does not expose prefill/cache counters; refusing unverified calibration')
    return (found['vllm:request_prefill_time_seconds_sum'], found['vllm:request_prefill_time_seconds_count'],
            found['vllm:prefix_cache_hits_total'])


async def benchmark(args):
    from transformers import AutoTokenizer
    model = next(iter(catalog().values()))
    tokenizer = AutoTokenizer.from_pretrained(str(model_path(model)), local_files_only=True)
    samples, decodes, overheads, reports = [], [], [], []
    async with httpx.AsyncClient(timeout=120) as client:
        # Warm kernels before timing and ensure the metrics family has observations.
        _, warm_count, _ = await prefill_counters(client, args.url)
        (await client.post(args.url+'/v1/completions', json={'model':model['id'],'prompt':'Warm up','max_tokens':2})).raise_for_status()
        for _ in range(60):
            _, observed_count, _ = await prefill_counters(client, args.url)
            if observed_count > warm_count:
                break
            await asyncio.sleep(.5)
        if observed_count - warm_count != 1:
            raise RuntimeError('Warm-up metrics missing or concurrent inference traffic detected')
        for length in args.lengths:
            times=[]
            for trial in range(args.repeats):
                prompt = uuid.uuid4().hex + ' ' + 'Distributed systems coordinate workers. '*400
                tokens=tokenizer.encode(prompt, add_special_tokens=False)[:length]
                before_sum, before_count, before_hits=await prefill_counters(client,args.url)
                start=time.monotonic(); first=last=None; usage=None; text=''
                async with client.stream('POST',args.url+'/v1/completions',json={'model':model['id'],'prompt':tokens,'max_tokens':32,'min_tokens':32,'temperature':0,'stream':True,'stream_options':{'include_usage':True}}) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith('data: ') or line=='data: [DONE]':
                            continue
                        item=json.loads(line[6:])
                        if item.get('usage'):
                            usage=item['usage']
                        if any(c.get('text') for c in item.get('choices',[])):
                            last=time.monotonic()
                            first=first or last
                if not usage or not first or usage['completion_tokens']<2:
                    raise RuntimeError('Missing token usage or output')
                # Wait for precisely one measured request. Concurrent traffic invalidates calibration.
                for _ in range(60):
                    after_sum,after_count,after_hits=await prefill_counters(client,args.url)
                    if after_count>before_count:
                        break
                    await asyncio.sleep(.5)
                if after_count-before_count != 1:
                    raise RuntimeError('Calibration requires exactly one isolated request per trial')
                # vLLM 0.10.2 omits prompt_tokens_details when cached_tokens=0.
                # Check the native counter instead of assuming missing means zero.
                if after_hits != before_hits:
                    raise RuntimeError('Cold calibration requires zero additional engine cache hits')
                prefill=(after_sum-before_sum)*1000
                ttft=(first-start)*1000
                tpot=(last-first)*1000/(usage['completion_tokens']-1)
                times.append(prefill); decodes.append(tpot); overheads.append(max(0,ttft-prefill))
                reports.append({'prompt_tokens':length,'prefill_ms':prefill,'ttft_ms':ttft,'tpot_ms':tpot})
            samples.append({'prompt_tokens':length,'cached_tokens':0,'concurrency':0,'prefill_ms':max(times)})
    table={'source':'measured','profile':model['profiles'][0],'model_revision':model['revision'],
           'scope':'isolated cold-cache, one active request, whole GPU; no distributed-transfer calibration',
           'lookup_ms':0,'overhead_ms':statistics.median(overheads),'bandwidth_bytes_per_ms':1,
           'transfer_startup_ms':0,'decode_ms':statistics.median(decodes),'samples':samples}
    Path(args.output).write_text(json.dumps(table,indent=2)+'\n')
    print(json.dumps({'calibration':args.output,'measurements':reports},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--url',default='http://127.0.0.1:8001')
    parser.add_argument('--output',default='config/calibration-local.json')
    parser.add_argument('--repeats',type=int,default=2)
    parser.add_argument('--lengths',type=int,nargs='+',default=[128,512,1024,1536],
                        help='Prompt-token lengths to benchmark with cold KV cache')
    asyncio.run(benchmark(parser.parse_args()))
