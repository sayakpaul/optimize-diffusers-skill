# Profiling and compilation

## Locate the bottleneck

Use a separate worker for traces. Warm it as for timing, then capture a full representative request with CPU and CUDA activities in `torch.profiler` or Nsight Systems. Export a timeline. Label conditioning, scheduler, denoiser and decode outside compiled functions. Enable shapes, stacks or allocation history in focused follow-ups if needed. Keep debug output outside the temporary compiler cache. Avoid distributing prompts, paths or generated code containing private inputs.

Rank operations by total device time across all invocations and check the call count. Use the timeline to follow a CPU call through its launch to the GPU kernel. For overlapping streams, measure the union of busy intervals to estimate idle time. Adding every kernel duration can overstate the time a change could save. Compare the same interval before and after a change and confirm the result with profiling disabled.

For Inductor diagnostics set `TORCH_LOGS="graph_breaks,recompiles,output_code"` before starting the worker and capture stderr. Use `guards`, `dynamic` or `cudagraphs` individually when relevant and supported. Preserve the generated file before the cache context exits. Compare eager and compiled traces at the same shapes. If a trace covers a few steps, isolate repeated regions and label any extrapolation. Exclude one-time work from that multiplier.

| Observation | Follow the evidence |
| --- | --- |
| CPU waits on a stream | Locate the triggering API, its call site and preceding GPU work. Check device-to-host copies, `.item()`, `.tolist()`, Python branches on tensors, nonzero and scheduler indexing. Separate unavoidable final materialization and timer synchronization from loop stalls. |
| Empty GPU intervals | Check all streams. Line up gaps with CPU dispatch, compilation, input preparation, allocator activity and dependency waits. A long host wait can overlap useful GPU work. Verify the gap disappears after the change. |
| Many short launches | Inspect graph breaks, repeated casts, concatenations, layout copies and pointwise chains. Compare a larger compiled region or CUDA graph replay. Count launches and measure the affected region again. |
| Attention dominates | Verify the actual kernel, mask semantics, padding, head dimensions, causal behavior, dtype and device support. Compare native SDPA with compatible alternatives on both short and long inputs. Check that only the intended components changed. |
| Decoder dominates | Separate VAE or codec compute from output transfers. Time the decoder, submodules and layout conversions. State precisely which methods were compiled. Compare peak memory and check seams. |
| Unexpected memory peak | Inspect live allocations and lifetimes through conditioning, guidance, denoising and decode. Check retained outputs, duplicate weights, graph pools and temporary copies. Count the cost of any rematerialization or transfers. |

A synchronization count alone cannot establish that a scheduler edit helps. Show the call site, change in exposed idle time and paired full-request latency. Verify timestep order, dtype, noise scaling and callbacks. A nonblocking copy only helps if useful work can overlap it and the consumer reads the result safely.

## Resolve compilation failures first

1. Use the strict check in the measurement guide from call one. A **graph break** ends a captured region. **Recompilation** happens when an existing graph's guards fail. Several distinct modules can each compile for the first time. Use guard logs to distinguish them. A clean timed loop can hide a recompile between positive and negative passes of the first request.
2. Reproduce with the smallest real input pair. Compare sizes, strides, scalar timestep types, mask presence, optional inputs, Python state and module identity. Use `fullgraph=True` on the intended region to expose breaks. Inspect the specific failing guard before changing the model.
3. Test fixed shapes against automatic or dynamic specialization. Check accidental equality constraints on independently varying dimensions. Consider local compiler settings before editing forward logic. Avoid blanket guard suppression and global private flags. Record version-specific workarounds and test their removal.
4. Rerun strict checks and measure. If a failing baseline needs a permissive run to quantify the cost, isolate and label it with its guard logs. A fix may save only cold time. Keep a source change for a measured benefit or an explicit compile compatibility requirement. Add a regression test covering the triggering pair.

## Compare compiled configurations

- Start with default Inductor settings. Compare regional compilation via `compile_repeated_blocks` where the model declares repeated blocks and whole-module compilation via `module.compile` or `torch.compile`. Check that the callable the pipeline invokes actually runs the compiled region. Calling `vae.decode` can bypass a compiled `vae.forward`.
- For host launch overhead try `reduce-overhead`. For expensive matrix operations compare `max-autotune` and its no-CUDA-graphs variant when available. Inspect graph skips, mutation, output reuse, first-call cost and memory. Use a named mode or explicit options supported by this build. Do not assume a winning setting transfers across devices, shapes or PyTorch versions.
- Inspect the generated wrapper for external GEMMs, fused pointwise and reduction kernels, input strides, inserted copies and intermediate writes. Map each candidate to profiler times and call counts. Check which passes Inductor already fused. If a region takes fraction f of nonoverlapping critical-path time, even eliminating it entirely caps speedup at 1 / (1 − f) with other costs unchanged.

## Validate layout changes

Replay real activations with the original strides. Compare computation on the complete sequence, a sliced view and an explicit contiguous copy including the copy cost. Inspect bias fusion and accumulation precision. Test the compiled call site as well as eager dispatch.

In an [Ideogram 4.6 B200 replay](https://github.com/sayakpaul/ideogram46-b200#other-optimizations) with batch two, projecting only image tokens left a gap between samples. The biased linear layer changed from `addmm` to `bmm` plus bias. The full projection took 0.213 ms, the view 1.021 ms and the contiguous slice 0.276 ms. The copy restored `addmm` and exact agreement, but the full projection remained fastest. Batch one alone would have missed the layout issue. Check the installed implementation before applying any analogous edit.

## Probe linear row strides

A contiguous matrix can still be slow. Try changing the distance between consecutive rows while keeping every product the same. From the skill root, run [probe_linear.py](../scripts/probe_linear.py) with CUDA or ROCm PyTorch. This synthetic example uses BF16.

```bash
python scripts/probe_linear.py --rows 4137 --in-features 12288 --out-features 4608 --gaps 0 64 --profile
```

For a real projection, import `probe` from `scripts.probe_linear` and call `probe(x, weight, bias, gaps=[0, 64])` on the original eager views. Use `x[..., rows, in_features]`, `weight[out_features, in_features]` and an optional bias vector. Keep the sweep small. Each extra layout holds another copy of that tensor.

- Read the first row as the baseline. A `null` gap preserves the original view, `0` packs a noncontiguous view and `64` leaves 64 unused elements after each row. The probe skips redundant packing for contiguous tensors and varies inputs and weights independently. Check the actual strides, especially with batched slices.
- Compare `prepared` with `with_input_copy`, which repacks the changing input on every call. Both use prepared weights. Check `copies` for separate conversion costs. Count weight preparation each time weights change. If the preceding operation can write the desired layout directly, time both operations together.
- Check `vs_original` for each path. The probe recomputes outputs after timing and retains mismatches. Inspect `prepared_aten_ops` with `--profile` for implicit copies. Repeat surprising results in a fresh process with `--reverse` to reverse the initial order before rotation.

The same change had opposite effects on two ROCm systems. These are eager BF16 down projections at the shape above, with 64 extra elements between rows of both matrices. Each layout matched its local reference on the captured inputs.

| GPU and PyTorch | Original | Prepared | Including input copy |
|---|---:|---:|---:|
| Radeon 8060S, 2.9.1 | 26.60 ms | 12.38 ms | 13.65 ms |
| Instinct MI300X, 2.12.1 | 0.848 ms | 0.811 ms | 0.881 ms |

Both used ROCm 7.2 builds, five warmups and ten measurements per path. The Radeon row is one capture. The Instinct row summarizes three process medians over two blocks. Compare within a row. On the Instinct even the prepared path lost to a tuned packed control (0.686 ms). Retime the surrounding block and full request.

### When exact agreement matters

Try this sliced batch from the skill root. Packing the input switched the same Radeon from `bmm` plus bias to `addmm`. Even including the copy, it was faster, but 13,524 of 49,344 outputs changed. Compare the first row with `input_gap=0, weight_gap=null`. Dispatch and differences depend on the stack.

```python
import torch
from scripts.probe_linear import probe

g = torch.Generator(device="cuda").manual_seed(10)
opts = dict(device="cuda", dtype=torch.bfloat16, generator=g)
weight = torch.randn(96, 128, **opts)
x = torch.randn(2, 264, 128, **opts)[:, :257]
bias = torch.randn(96, **opts)
report = probe(x, weight, bias, gaps=[0, 64], profile=True)
for row in report["rows"]:
    trial = row.get("with_input_copy", row["prepared"])
    print(row["input_gap"], row["weight_gap"], trial["median_ms"], trial["vs_original"])
```

## Probe accumulation order

If a replacement matmul changes values, check casts, precision settings and handling of the last tile first. For an FP32 batched matmul, [probe_accumulation.py](../scripts/probe_accumulation.py) tests one hypothesis. Could the kernel start the sum at a different term for each group of output columns?

```bash
python scripts/probe_accumulation.py --batch 18 --m 4137 --k 256 --n 4137 \
  --transpose-rhs --offsets 0 64 128 192
```

Match the original shape and right operand layout. The example uses about 1.15 GiB just for the output. Omit the size flags for a small smoke test. The script uses CUDA or ROCm if available and otherwise runs on CPU. It checks an all-ones product, then replaces two adjacent terms with opposite powers of two. Their sum is zero, but small additions can disappear next to either large term. Moving this pair tests the same candidate order more than once.

- Read `first_row_groups` as column intervals with an exclusive stop. Each value corresponds to one offset. Inspect `entries_different_from_first_row` before generalizing to other rows or batches.
- On a Radeon 8060S, offset zero gave 254, 62, 126 and 190 for successive groups of 32 columns. All four offsets were consistent with serial sums starting at 0, 64, 128 and 192 and wrapping once. Multiple orders can give the same answer.
- An empty `possible_serial_starts` rules out this simple model for that group. For example, try `--batch 18 --m 4137 --k 4137 --n 256 --offsets 0 64 128 192 4096` with a contiguous right operand. Several groups had no fit on that Radeon. A parallel reduction or separate tail can behave differently.

This is a synthetic numerical diagnostic. Verify any proposed implementation on real activations and the final output suite. Measure performance separately.

## Probe attention boundaries

When a small length change alters attention time, hold K and V fixed and vary only the query rows. With unmasked, noncausal SDPA, adding independent queries preserves the mathematical result for the shared rows. Changing K/V length changes the softmax.

From the skill root, run [probe_sdpa.py](../scripts/probe_sdpa.py) in a separate worker with CUDA or ROCm PyTorch. This synthetic example tests an image sequence plus text near a multiple of 128.

```bash
python scripts/probe_sdpa.py --heads 18 --dim 256 --kv 4137 --queries 4137 4223 4224 --split-at 4096 --profile
```

- The probe uses transposed BF16 inputs by default. It rotates trials across lengths and the original layout, contiguous K/V and contiguous Q/K/V. Event samples in milliseconds include any copies. Compare layouts at the **same length**. Inspect `vs_original` for changes from packing and `vs_shortest_prefix` for changes on the common queries.
- Optional `--split-at` tests two sequential calls on disjoint query slices. Both see all K/V. The timer includes concatenating their outputs. Use a split inside the shortest query. Splitting can change dispatch and rounding, and extra launches or the join can cost more than they save.
- For real inputs, call `probe(q, k, v, [n - 1, n])` from `scripts.probe_sdpa` with the actual `[batch, heads, sequence, head_dim]` views and `n = q.size(2)`. Only replay eager, unmasked, noncausal SDPA with equal head counts, default scale and zero dropout. Keep captured tensors local.
- `--profile` records ATen dispatch in separate calls after timing. A generic SDPA event alone cannot identify the device kernel. Confirm the kernel in a GPU trace. Check whether the installed model already packs tensors. Retime the block and full request with the real masks, padding, copies and output checks before recommending a change.

## Separate decoder work from image conversion

Time the decoder on the same latent, then time the path from its output to the requested image type, including the device transfer. If a layout edit saves little, inspect the strides after each upsampling block. A convolution may already have restored the original layout. Profile normalization and activation separately before changing more convolutions.

For 8-bit RGB output, compare rounding on the device before transfer with the original CPU conversion. Preserve normalization, clipping and rounding, and compare decoded bytes. Keep floating-point outputs on their original path. Include image construction in both full-request timings.

## Custom denoiser kernels

Only proceed if the best compiled control still spends meaningful time on identifiable denoiser work. Estimate milliseconds saved per request, including copies, packing and integration. Try an existing supported implementation first.

1. Follow [Hugging Face Kernels](https://huggingface.co/docs/kernels/) conventions. Use the Nix builder exclusively for new kernel packages in this workflow. Pin the builder and dependencies in `flake.nix` and `flake.lock`, define variants in `build.toml` and include operator sources and tests. Build from a clean source snapshot. For a flake exposing the default package use `nix build --no-update-lock-file .#default`. Record the exact source and output. Separate package build time and device JIT time.
2. Load the built package through the intended Kernels API. Verify the resolved path, registered namespace, device variant and profiler kernel names. Test shape and dtype inference, fake tensor support, mutation and alias contracts, strides, tails and low-precision rounding. Run eager and compiled comparisons with real activations and relevant masks.
3. Benchmark the operator, enclosing block and complete request against the same compiled control. Reinspect generated code around opaque calls for lost fusion and extra copies. In one B200 test a fused SwiGLU projection improved its isolated median from 797 to 738 µs yet slowed complete requests by 4–8%. Keep the compiled implementation in such cases.
4. If publishing is requested, confirm the destination, review the package contents and test the pinned Hub revision in a clean worker without local overrides. Use `trust_remote_code=True` only for explicitly trusted code. Verify the loaded artifact and repeat the quality and timing checks.
