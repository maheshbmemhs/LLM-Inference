"""Aggregate externally measured prefill/decode samples into a predictor table.

Input JSONL must contain GPU profiler or engine prefill timings, not client TTFT.
All samples must share model revision, GPU profile, dtype, and KV layout.
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def build(rows, profile, model_revision):
    grouped = defaultdict(list)
    for row in rows:
        if row['profile'] != profile or row['model_revision'] != model_revision:
            raise ValueError('Calibration cannot mix profiles or model revisions')
        if not 0 <= row['cached_tokens'] < row['prompt_tokens'] or row['prefill_ms'] <= 0 or row['concurrency'] < 0:
            raise ValueError('Invalid sample')
        grouped[(row['prompt_tokens'], row['cached_tokens'], row['concurrency'])].append(row['prefill_ms'])
    if not grouped:
        raise ValueError('No measurements')
    # p90 nearest-rank protects against an optimistic average.
    import math
    samples = [{'prompt_tokens':p,'cached_tokens':c,'concurrency':n,
                'prefill_ms':sorted(v)[math.ceil(.9*len(v))-1]} for (p,c,n),v in grouped.items()]
    fields = ['lookup_ms','overhead_ms','bandwidth_bytes_per_ms','transfer_startup_ms','decode_ms']
    result = {'source':'measured','profile':profile,'model_revision':model_revision,'samples':samples}
    for field in fields:
        result[field] = statistics.median(row[field] for row in rows)
        if result[field] < 0 or field in ('bandwidth_bytes_per_ms','decode_ms') and result[field] == 0:
            raise ValueError(f'Invalid {field}')
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('--profile',required=True)
    parser.add_argument('--model-revision',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    rows=[json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
    Path(args.output).write_text(json.dumps(build(rows,args.profile,args.model_revision),indent=2)+'\n')
