"""Probe eager, unmasked, noncausal SDPA on CUDA or ROCm. No model download required."""

import argparse
import json
import statistics

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

LAYOUTS = ("original", "pack_kv", "pack_qkv")


def attention(q, k, v, layout, split_at=None):
    if layout == "split_q":
        # Both calls use every key and value. The timed operation includes the join.
        left = sdpa(q[:, :, :split_at], k, v, dropout_p=0.0, is_causal=False)
        right = sdpa(q[:, :, split_at:], k, v, dropout_p=0.0, is_causal=False)
        return torch.cat((left, right), dim=2)
    # Keep the copies inside the measured operation. contiguous() can be a no-op.
    if layout == "pack_qkv":
        q = q.contiguous()
    if layout in ("pack_kv", "pack_qkv"):
        k, v = k.contiguous(), v.contiguous()
    return sdpa(q, k, v, dropout_p=0.0, is_causal=False)


def error(actual, reference):
    delta = (actual.float() - reference.float()).abs()
    if not torch.isfinite(delta).all():
        raise ValueError("Non-finite SDPA output or difference")
    return dict(changed=delta.count_nonzero().item(), max_abs=delta.max().item(), mean_abs=delta.mean().item())


def dispatch(*args):
    # A separate CPU trace identifies ATen operators without requiring GPU tracing privileges.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        attention(*args)
        torch.cuda.synchronize()
    return sorted({e.key for e in trace.key_averages() if e.key.startswith("aten::") and "attention" in e.key})


def time_cases(q, k, v, cases, warmups, runs, split_at):
    events = {}
    for case in cases:
        pairs = []
        for _ in range(runs):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            # Initialize lazy event handles before the measurement.
            start.record()
            end.record()
            pairs.append((start, end))
        events[case] = pairs
    torch.cuda.synchronize()
    for i in range(-warmups, runs):
        # Rotate the order to avoid always placing the same case first.
        offset = i % len(cases)
        for n, layout in cases[offset:] + cases[:offset]:
            query = q[:, :, :n]
            if i < 0:
                attention(query, k, v, layout, split_at)
                continue
            start, end = events[n, layout][i]
            start.record()
            attention(query, k, v, layout, split_at)
            end.record()
    torch.cuda.synchronize()
    return events


@torch.inference_mode()
def probe(q, k, v, lengths, *, split_at=None, warmups=5, runs=10, profile=False):
    """Replay prefixes of Q with fixed K/V. Inputs use [batch, heads, sequence, head_dim]."""
    for x in (q, k, v):
        if x.ndim != 4 or x.layout != torch.strided or min(x.shape) < 1:
            raise ValueError("Expected nonempty, strided [batch, heads, sequence, head_dim] tensors")
        if x.device != q.device or x.dtype != q.dtype or x.shape[:2] != q.shape[:2] or x.size(3) != q.size(3):
            raise ValueError("Q, K and V must share device, dtype, batch, head count and head dimension")
    if k.shape != v.shape or q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("Use matching K/V shapes and BF16, FP16 or FP32 inputs")
    if (
        not lengths
        or len(set(lengths)) != len(lengths)
        or any(type(n) is not int or not 1 <= n <= q.size(2) for n in lengths)
    ):
        raise ValueError("Supply distinct positive query lengths within Q")
    if any(type(n) is not int or n < 1 for n in (warmups, runs)):
        raise ValueError("Warmups and runs must both be positive integers")
    if split_at is not None and (type(split_at) is not int or not 0 < split_at < min(lengths)):
        raise ValueError("split_at must be a positive integer below the shortest query length")
    if not q.is_cuda:
        raise ValueError("GPU event timing requires CUDA or ROCm")

    lengths = sorted(lengths)
    layouts = (*LAYOUTS, "split_q") if split_at is not None else LAYOUTS
    cases = [(n, layout) for n in lengths for layout in layouts]
    with torch.cuda.device(q.device):
        events = time_cases(q, k, v, cases, warmups, runs, split_at)

        # Recompute outputs after timing. Compare copies at the same length, and
        # length changes only on the shared rows of independent, unmasked queries.
        rows = []
        for n in lengths:
            query = q[:, :, :n]
            original = attention(query, k, v, "original")
            if n == lengths[0]:
                prefix = original
            for layout in layouts:
                ms = [a.elapsed_time(b) for a, b in events[n, layout]]
                out = original if layout == "original" else attention(query, k, v, layout, split_at)
                row = dict(queries=n, layout=layout, samples_ms=ms, median_ms=statistics.median(ms))
                row["vs_original"] = error(out, original)
                row["vs_shortest_prefix"] = error(out[:, :, : prefix.size(2)], prefix)
                if profile:
                    row["aten_attention_ops"] = dispatch(query, k, v, layout, split_at)
                rows.append(row)

        return dict(
            torch_version=torch.__version__,
            cuda=torch.version.cuda,
            hip=torch.version.hip,
            gpu=torch.cuda.get_device_name(),
            dtype=str(q.dtype),
            split_at=split_at,
            warmups=warmups,
            runs=runs,
            inputs=[dict(shape=list(x.shape), stride=list(x.stride())) for x in (q, k, v)],
            rows=rows,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", required=True, nargs="+", type=int, help="Q lengths to compare")
    parser.add_argument("--kv", required=True, type=int, help="Fixed K/V length")
    parser.add_argument("--heads", required=True, type=int)
    parser.add_argument("--dim", required=True, type=int, help="Head dimension")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--split-at", type=int, help="Also split Q at this row and join two SDPA outputs")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--profile", action="store_true", help="Trace ATen attention operators separately")
    args = parser.parse_args()
    if min(args.batch, args.heads, args.dim, args.kv, *args.queries) < 1:
        parser.error("All dimensions must be positive")
    if args.warmups < 1 or args.runs < 1 or len(set(args.queries)) != len(args.queries):
        parser.error("Use positive warmups and runs and distinct query lengths")
    if args.split_at is not None and not 0 < args.split_at < min(args.queries):
        parser.error("--split-at must be positive and below the shortest query length")
    if not torch.cuda.is_available():
        parser.error("Requires PyTorch with an available CUDA or ROCm GPU")

    generator = torch.Generator(device="cuda").manual_seed(13)

    def sample(n):
        x = torch.randn(
            args.batch, n, args.heads, args.dim, device="cuda", dtype=getattr(torch, args.dtype), generator=generator
        )
        return x.transpose(1, 2)

    try:
        result = probe(
            sample(max(args.queries)),
            sample(args.kv),
            sample(args.kv),
            args.queries,
            split_at=args.split_at,
            warmups=args.warmups,
            runs=args.runs,
            profile=args.profile,
        )
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(synthetic_seed=13, **result), indent=2))


if __name__ == "__main__":
    main()
