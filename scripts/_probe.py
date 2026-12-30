"""Device-event timing and output checks shared by the eager probes."""

import torch


def error(actual, reference):
    if actual.shape != reference.shape or actual.dtype != reference.dtype or actual.device != reference.device:
        raise ValueError("Output shape, dtype or device changed")
    delta = (actual.float() - reference.float()).abs()
    if not torch.isfinite(delta).all():
        raise ValueError("Non-finite output or difference")
    return dict(changed=delta.count_nonzero().item(), max_abs=delta.max().item(), mean_abs=delta.mean().item())


def aten_ops(run):
    """Trace ATen dispatch without requiring device tracing privileges."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        run()
        torch.cuda.synchronize()
    return sorted({event.key for event in trace.key_averages() if event.key.startswith("aten::")})


def time_cases(cases, run, warmups, runs):
    """Time on the current device and stream. The caller selects the device."""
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
        for case in cases[offset:] + cases[:offset]:
            if i < 0:
                run(case)
                continue
            start, end = events[case][i]
            start.record()
            run(case)
            end.record()
    torch.cuda.synchronize()
    return events
