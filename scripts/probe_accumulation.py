"""Probe FP32 batched matmul rounding with a moving cancellation pair."""

import argparse
import json

import torch


def possible_starts(k, offsets, values):
    """Fit a serial sum starting at s and wrapping from k - 1 to 0.

    A large term erases all preceding ones. If the pair straddles the
    start, the second large term comes last and the answer is also zero.
    A parallel tree can mimic a serial result or fit no start at all.
    """
    candidates = None
    for p, count in zip(offsets, values, strict=True):
        if not 0 <= count <= k - 2 or int(count) != count:
            return []
        starts = {(p + 2 + int(count)) % k}
        if count == 0:
            starts.add(p + 1)
        candidates = starts if candidates is None else candidates & starts
    return sorted(candidates)


def groups(k, offsets, sweeps):
    """Encode adjacent columns with the same results as half-open intervals."""
    spans = []
    for col, values in enumerate(zip(*sweeps, strict=True)):
        if not spans or spans[-1]["values"] != list(values):
            spans.append(dict(first=col, stop=col, values=list(values),
                              possible_serial_starts=possible_starts(k, offsets, values)))
        spans[-1]["stop"] += 1
    return spans


@torch.inference_mode()
def probe(batch, m, k, n, *, offsets=(0,), transpose_rhs=False, device="cpu"):
    """Run [batch,m,k] @ [batch,k,n]. Preserve shape, strides and storage across probes."""
    offsets = list(offsets)
    if any(type(x) is not int or x <= 0 for x in (batch, m, k, n)) or not 2 <= k <= 2**24:
        raise ValueError("Use positive dimensions and 2 <= k <= 2**24 for exact counts of ones")
    if not offsets or any(type(p) is not int or not 0 <= p < k - 1 for p in offsets):
        raise ValueError("Each offset needs room for two adjacent terms")
    if len(set(offsets)) != len(offsets):
        raise ValueError("Use distinct offsets")

    opts = dict(dtype=torch.float32, device=device)
    lhs = torch.ones(batch, m, k, **opts)
    rhs = torch.ones(batch, n, k, **opts).mT if transpose_rhs else torch.ones(batch, k, n, **opts)
    samples, changed = [], []
    with torch.autocast(lhs.device.type, enabled=False):
        if not torch.all(torch.bmm(lhs, rhs) == k):
            raise ValueError("The all-ones control failed")
        for p in offsets:
            rhs[:, p, :] = 2.0**70
            rhs[:, p + 1, :] = -(2.0**70)
            y = torch.bmm(lhs, rhs)
            if not torch.isfinite(y).all():
                raise ValueError("Non-finite output on the cancellation input")
            samples.append(y[0, 0].tolist())
            changed.append(int((y != y[0, 0]).count_nonzero()))
            del y
            rhs[:, p:p + 2, :] = 1
    return dict(
        torch_version=torch.__version__, hip=torch.version.hip, cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(lhs.device) if lhs.is_cuda else str(lhs.device),
        matmul_precision=torch.get_float32_matmul_precision(),
        lhs_shape=list(lhs.shape), rhs_shape=list(rhs.shape), rhs_stride=list(rhs.stride()),
        offsets=offsets, exact_sum=k - 2, entries_different_from_first_row=changed,
        first_row_groups=groups(k, offsets, samples),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--m", type=int, default=128)
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--offsets", type=int, nargs="+", default=[0])
    parser.add_argument("--transpose-rhs", action="store_true", help="Use a transposed view of [batch,n,k]")
    print(json.dumps(probe(**vars(parser.parse_args())), indent=2, allow_nan=False))
