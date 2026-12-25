# Isolated measurements

## Allocate the device

Use the host scheduler. On the shared B200 host, read `/raid/gpus/README.md` and follow the local GPU claims skill if available. For each GPU job, including tests and traces, use a wrapper that checks availability, claims with a unique note, pins the process, and releases only that claim on exit. A minimal Bash pattern for one timed worker follows.

```bash
set -euo pipefail
tool=/raid/gpus/gpu
note="agent: Diffusers latency comparison ($$-$(date +%s))"
free=$("$tool" free --for timing)
gpu=${free%%,*}
[[ -n "$gpu" ]] || exit 1
"$tool" claim "$gpu" --mode exclusive --priority P1 --hours 2 --note "$note"
trap '"$tool" release "$gpu" --note "$note"' EXIT
pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
[[ -z "$pids" ]] || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
"$@"
```

Use `free --for tests`, shared P2 and allow shared occupancy for correctness jobs. If busy or the claim races, wait or retry another eligible device. Renew before expiry. Check occupancy during long timings, discard contaminated runs with an explanation and rerun. Never edit claims by hand or stop other jobs. Check release after interruptions. On other hosts use their allocation mechanism.

## Freeze a comparison

Keep one directory per setup and one JSON record per workload in it. Use separate roots for independent trials. Record the raw inputs or a stable digest of the **contents** of the prompts, conditioning and media. Freeze reference inputs once, even when another pipeline produces them.

- Put shared conditions in a nonempty `match` dictionary. Include model and revision, hardware, software, dtype, input digest, seed, dimensions, batch, scheduler settings, guidance, output type and timing boundary. Keep deliberate differences in a separate setup record with the exact code revision, patches, processors, compilation flags and device placement.
- Run each pair of workload and setup in a new interpreter. Avoid forking after CUDA initialization. Prime weight downloads separately. If using remote compiler caches or custom cache paths, disable or isolate them too. Record which caches were cold.
- Start from the existing benchmark when sound. Adapt this pattern for one CUDA device and a pipeline that accepts a single generator. Supply an uncompiled, evaluation-mode `pipe`, its actual `denoiser` module, immutable `kwargs` without a generator, `match` including an integer seed, and a `mode`. Use the supported generator device. For per-item generators recreate the whole list. Restore any other mutable state between calls.

```python
import os
import socket
import time

import torch
from torch._inductor.utils import fresh_inductor_cache

warmups, runs = 5, 10
torch.compiler.reset()
with fresh_inductor_cache(), torch._dynamo.config.patch(error_on_recompile=True), torch.inference_mode():
    events, per_call, seconds = [], [], []

    @torch._dynamo.on_compile_start
    def record_compile(event):
        events.append(str(event.compile_id))

    torch.cuda.synchronize()
    start = time.perf_counter()
    if mode == "blocks":
        denoiser.compile_repeated_blocks(fullgraph=True, dynamic=False)
    elif mode == "whole":
        denoiser.compile(fullgraph=True, dynamic=False)
    elif mode != "eager":
        raise ValueError(mode)
    torch.cuda.synchronize()
    setup_s = time.perf_counter() - start

    for i in range(warmups + runs):
        if i == warmups:
            torch.cuda.reset_peak_memory_stats()
        generator = torch.Generator("cuda").manual_seed(match["seed"])
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = pipe(**kwargs, generator=generator)
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
        per_call.append(events.copy())
        if i and events:
            raise RuntimeError(f"New compilation on call {i + 1}: {events}")
        events.clear()
        if i + 1 < warmups + runs:
            del output

    result = dict(
        match=match,
        host=socket.gethostname(),
        pid=os.getpid(),
        inductor_cache=os.environ["TORCHINDUCTOR_CACHE_DIR"],
        strict_first_call=True,
        compile_events=per_call,
        setup_s=setup_s,
        warmup_s=seconds[:warmups],
        wall_s=seconds[warmups:],
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
```

Save `result` as JSON and the final `output` after timing. Include the setup record. The script below uses the directory name as the column and filename stem as the workload. Do not overwrite prior runs. If loading applies compilation, move loading inside the fresh context and time it separately. Distinguish loading, setup, first request (including lazy work) and steady state. For CUDA graphs, materialize any outputs needed later before storage can be reused.

These private PyTorch APIs vary. Check this build and the local Diffusers `tests/models/testing_utils/compile.py`. If the cache helper is missing, set a unique empty `TORCHINDUCTOR_CACHE_DIR` before importing torch in each worker, still reset the compiler, and remove only that worker's cache after exit. Use compiler logs to verify behavior if callbacks are unavailable. Never report an unobserved check as passed. Confirm that compiled variants actually compiled the path in use.

## Choose the timing boundary

- Time the same full public request and normal return type. Consume lazy results before stopping the timer. For streaming also timestamp the first usable chunk. Synchronize every participating device at both boundaries for sharded inference. Include input processing and output conversion as deployed. State whether model loading, file I/O or transport are included.
- Use CUDA events for a warmed component on its stream. Record start, issue a batch of repetitions, record end, synchronize the end event and divide `start.elapsed_time(end)` by the count. Order any auxiliary streams explicitly. Events measure the stream interval, which can include launch gaps. Use a timeline to attribute kernel time.
- Avoid a synchronization per denoising step, iteration-level cache clearing, profiling, verbose logging and image saves inside a timed region. Check for growing allocator use or stale outputs. Peak allocated tensor memory differs from reserved or process memory. Measure cold peaks separately if memory limits matter.

## Interpret the samples

Inspect warmups and timed samples in order. A trend, late autotuning, throttling or launch stalls warrant more warmup or a clean rerun. Preserve raw samples. For long generations adapt counts to cost, disclose reduced confidence and avoid tail claims from a handful of samples.

For the record format above, run the bundled comparison from the skill directory. Pass only directories of matching JSON records, in the order to display.

```bash
python scripts/compare.py --details /path/to/eager /path/to/blocks /path/to/final
```

Omit `--details` for just the summary. The script checks declared conditions, distinct worker IDs and cache paths, strict checking and repeat compile events. It assumes one trial with unique host/PID pairs and cache paths. For isolated containers or recycled PIDs verify process start times and cache isolation independently. It cannot verify machine occupancy or quality.

Review the table against outputs and the recorded flags. Use independent trials with orders A→B and B→A if the effect is close to noise. Report medians and spread, including unfavorable trials. Use baseline / candidate for speedup and 100 × (1 − candidate / baseline) for latency reduction. For a startup tradeoff, divide the extra cost through the first request by the positive saving per subsequent request to estimate additional requests needed to break even.
