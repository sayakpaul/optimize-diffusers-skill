---
name: optimize-diffusers
description: Profile, benchmark, and optimize PyTorch inference for Hugging Face Diffusers pipelines and related generative image, video, or audio models. Use for latency, throughput, or memory regressions, torch.compile and Inductor tuning, recompilations, CPU/GPU stalls, attention backends, kernel opportunities, and checking speedups against output quality.
---

# Optimize Diffusers inference

Find the simplest change that improves the user's workload and preserves output quality. For a diagnostic question, answer it from the relevant source, trace, or measurements. For an optimization task, implement the change, measure it, and leave a reproducible recipe.

## Establish what runs

1. Read the target checkout's `AGENTS.md`, relevant skills, style guidance (often `.ai/references/code_style.md`), and pipeline tests. Record the commit, local changes and `diffusers.__file__` from the benchmark interpreter. Check whether the proposed improvement already runs on this revision. Verify the active branch and operator dispatch in a trace.
2. Trace a request from input preparation through conditioning, the sampling loop, decoding and final conversion. Count actual calls, including guidance passes, repeated blocks, multiple denoisers and tiled or chunked decoding. Mark which costs recur per step and which occur once.
3. Choose the metric that matters. Default to full, warmed request latency on one GPU. Report first-call cost separately. For throughput, memory limits or streaming, also measure the relevant output rate, peak memory or time to first usable output.
4. Freeze inputs, weights, dtype, schedule, step count, guidance, output type and randomness across variants. Keep approximate changes such as fewer steps, quantization or feature caching in a separate experiment when in scope. Never quietly lower the workload or quality target.

## Measure before editing

Read [Measurement](references/measurement.md) before running benchmarks. Use [Workloads and quality](references/workloads.md) to pick supported cases and establish an eager reference.

- Cover a common request, an expensive request and cases that exercise different code paths. Include batch one and larger batches, repeated and unequal conditioning lengths, and relevant shape and guidance changes. Start with representative cases, then verify finalists across the requested matrix.
- Follow the machine's allocation rules. On a host with `/raid/gpus/gpu`, read `/raid/gpus/README.md` and claim, pin and release the GPU for every job. Use exclusive access for timings.
- Run **one workload and one configuration per fresh process**. Call `torch.compiler.reset()` and enter a fresh Inductor cache **before compilation**. Keep the cache alive for the whole run. Test shape switching separately when the deployment reuses a pipeline.
- Fail on unexpected recompilation from the first call, including warmup. Diagnose it before further tuning. Check for new compilations on repeats too. Prove the fix helps first-call latency, warmed latency, memory or a requested correctness goal.
- Start with five complete warmups including the first call and ten timed calls. Inspect the sample sequence and extend unstable runs. Synchronize the GPU before and after each wall-clock measurement. Keep profiling and artifact writes outside timings.

## Iterate on measured costs

Read [Profiling and compilation](references/profiling.md) for the corresponding experiment. Keep an unchanged eager control and a strong compiled control. For abrupt SDPA latency changes, [probe attention boundaries](references/profiling.md#probe-attention-boundaries). For expensive linear layers, [probe row strides and copy costs](references/profiling.md#probe-linear-row-strides). If a replacement FP32 batched matmul changes values, [probe accumulation order](references/profiling.md#probe-accumulation-order).

1. Compare compilation of the repeated denoiser blocks, where supported, with compilation of the denoiser itself. Test settings that address the observed bottleneck. Record the exact compiled modules, flags, attention backend and decoder changes.
2. Profile the warmed pipeline on CPU and GPU. Connect an expensive region to source and generated Inductor code. Estimate the most time the proposed change can save per request. Start with the largest credible opportunity.
3. Change one thing at a time. Compare the candidate with its immediate parent on the same inputs. Inspect dispatch, time the full pipeline, and check the outputs. If multiple settings must change together, label the result as a bundle. Remove one change at a time from the finalist to resolve interactions.
4. Keep Diffusers code explicit. Inline single-use logic. Avoid `predict()` wrappers, speculative transfers in a once-per-request prompt encoder, and moving allocations or timestep arithmetic without a measured benefit. Check tensor lifetimes, precision and scheduler state when moving work across the loop. For library patches, test affected public behavior such as callbacks, adapters, offloading and return formats.
5. Prefer existing optimized operators. For this workflow, scope new custom kernels to the denoiser and build them exclusively with Nix using Hugging Face Kernels. Follow [the kernel checks](references/profiling.md#custom-denoiser-kernels) only when profiles justify the work.
6. Repeat small or surprising differences with fresh processes and reversed order. If a change fails quality checks or its end-to-end benefit is indistinguishable from run variation, keep it out of the recommended recipe and record the finding.

## Deliver the result

- Lead with a short table. Use one row per workload and columns for the original, each cumulative setup, and final speedup. Specify units, batch, sample counts and what each column adds. Mark the fastest measured choice per row and mention regressions. [compare.py](scripts/compare.py) generates this table from the measurement guide's JSON format.
- Distinguish cold and steady-state costs, device and wall time, and measured and projected savings. Include spread, peak memory, compile behavior, hardware and versions alongside the table or in linked raw results.
- Compare outputs from the **same request** across setups. State what was checked, what changed and what remains unverified. Keep failed cases visible.
- Leave a minimal runnable recipe with reproduction commands and matching tests. Keep experiments, traces, large media and rejected kernels separate. Publish artifacts or execute trusted remote code only as authorized.
- If execution is blocked, give the exact limitation and the evidence available. Label any remaining performance claims as hypotheses.
