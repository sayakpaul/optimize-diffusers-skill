"""Replay eager F.linear with different row strides on CUDA or ROCm."""

import argparse
import json
import statistics
from functools import partial
from itertools import product

import torch
from torch.nn.functional import linear

if __package__:
    from ._probe import aten_ops, error, time_cases
else:
    from _probe import aten_ops, error, time_cases


def copy_rows(tensor, gap):
    """Copy only logical elements. The gap is outside the view passed to linear."""
    width = tensor.size(-1)
    storage = tensor.new_empty((*tensor.shape[:-1], width + gap))
    return storage[..., :width].copy_(tensor)


def layouts(tensor, gaps):
    # None preserves the captured strides, including any gap between batches.
    yield None, tensor
    for gap in gaps:
        if gap or not tensor.is_contiguous():
            yield gap, copy_rows(tensor, gap)


def copy_then_linear(x, gap, weight, bias):
    return linear(copy_rows(x, gap), weight, bias)


def measure(calls, warmups, runs, reverse):
    order = list(reversed(calls)) if reverse else list(calls)
    events = time_cases(order, lambda key: calls[key](), warmups, runs)
    results = {}
    for key, pairs in events.items():
        samples = [a.elapsed_time(b) for a, b in pairs]
        results[key] = dict(median_ms=statistics.median(samples), samples_ms=samples)
    return results


def validate(gaps, warmups, runs):
    if not gaps or any(type(g) is not int or g < 0 for g in gaps) or len(set(gaps)) != len(gaps):
        raise ValueError("Supply distinct nonnegative integer gaps")
    if any(type(n) is not int or n < 1 for n in (warmups, runs)):
        raise ValueError("Warmups and runs must be positive integers")


def describe(tensor):
    return dict(shape=list(tensor.shape), stride=list(tensor.stride()))


@torch.inference_mode()
def probe(x, weight, bias=None, *, gaps=(0, 64), warmups=5, runs=10, reverse=False, profile=False):
    """Keep F.linear shapes, bias and values fixed. Gaps are in elements, not bytes."""
    tensors = (x, weight) if bias is None else (x, weight, bias)
    if any(t.layout != torch.strided or not t.numel() for t in tensors):
        raise ValueError("Expected nonempty strided tensors")
    if x.ndim < 2 or weight.ndim != 2 or x.size(-1) != weight.size(1):
        raise ValueError("Expected input [..., rows, in_features] and weight [out_features, in_features]")
    if bias is not None and bias.shape != (weight.size(0),):
        raise ValueError("Expected bias [out_features]")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32) or any(
        t.device != x.device or t.dtype != x.dtype for t in tensors
    ):
        raise ValueError("Use one device and one dtype (BF16, FP16 or FP32)")
    validate(gaps, warmups, runs)
    if not x.is_cuda:
        raise ValueError("GPU event timing requires CUDA or ROCm")

    with torch.cuda.device(x.device):
        inputs, weights = dict(layouts(x, gaps)), dict(layouts(weight, gaps))
        cases = list(product(inputs, weights))
        calls = {}
        for i, w in cases:
            calls[i, w, "prepared"] = partial(linear, inputs[i], weights[w], bias)
            if i is not None:
                calls[i, w, "with_input_copy"] = partial(copy_then_linear, x, i, weights[w], bias)
        times = measure(calls, warmups, runs, reverse)

        # Measure conversion separately, once per distinct layout. Weights can be
        # prepared at load time. The input normally changes on every invocation.
        copies = {
            (name, gap): partial(copy_rows, tensor, gap)
            for name, tensor, variants in (("input", x, inputs), ("weight", weight, weights))
            for gap in variants
            if gap is not None
        }
        costs = measure(copies, warmups, runs, reverse) if copies else {}

        # Recompute outside timing. Even two layouts of the same logical matrix
        # may select different reduction orders. Keep mismatches in the report.
        reference = linear(x, weight, bias)
        rows = []
        for i, w in cases:
            row = dict(
                input_gap=i,
                weight_gap=w,
                input_stride=list(inputs[i].stride()),
                weight_stride=list(weights[w].stride()),
            )
            for path in ("prepared", "with_input_copy"):
                key = i, w, path
                if key in calls:
                    row[path] = dict(**times[key], vs_original=error(calls[key](), reference))
            if profile:
                # Inspect implicit copies in linear separately from our explicit input copy.
                row["prepared_aten_ops"] = aten_ops(calls[i, w, "prepared"])
            rows.append(row)

        return dict(
            torch_version=torch.__version__, cuda=torch.version.cuda, hip=torch.version.hip,
            gpu=torch.cuda.get_device_name(), dtype=str(x.dtype), output_dtype=str(reference.dtype),
            input=describe(x), weight=describe(weight), bias=None if bias is None else describe(bias),
            warmups=warmups, runs=runs, reverse=reverse,
            copies=[dict(tensor=name, gap=gap, **timing) for (name, gap), timing in costs.items()],
            rows=rows,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True, type=int)
    parser.add_argument("--in-features", required=True, type=int)
    parser.add_argument("--out-features", required=True, type=int)
    parser.add_argument("--bias", action="store_true")
    parser.add_argument("--gaps", nargs="+", type=int, default=[0, 64], help="Extra elements per row")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--reverse", action="store_true", help="Reverse trial order before rotation")
    parser.add_argument("--profile", action="store_true", help="Trace prepared ATen calls after timing")
    args = parser.parse_args()
    if min(args.rows, args.in_features, args.out_features) < 1:
        parser.error("All dimensions must be positive")
    if not torch.cuda.is_available():
        parser.error("Requires PyTorch with an available CUDA or ROCm GPU")
    generator = torch.Generator(device="cuda").manual_seed(13)

    def sample(*shape):
        return torch.randn(*shape, generator=generator, device="cuda", dtype=getattr(torch, args.dtype))

    try:
        validate(args.gaps, args.warmups, args.runs)
        result = probe(
            sample(args.rows, args.in_features),
            sample(args.out_features, args.in_features),
            sample(args.out_features) if args.bias else None,
            gaps=args.gaps, warmups=args.warmups, runs=args.runs, reverse=args.reverse, profile=args.profile,
        )
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(synthetic_seed=13, **result), indent=2))


if __name__ == "__main__":
    main()
