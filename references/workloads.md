# Workloads and quality

## Pick cases from the actual pipeline

Read the pipeline signature, input checks, shape transformations and scheduler. Identify the allowed spatial and temporal multiples, minimum size, maximum sequence length, padding side, conditioning options and output formats. Record both public dimensions and the actual latent or token shapes. A requested size may be padded, cropped or rounded. Track how many times the model runs per user-visible step.

Select rows the model supports. Pair a normal deployment request with one that stresses a different branch. Avoid multiplying every axis blindly.

| Axis | Cases worth separating | Failure to look for |
| --- | --- | --- |
| Batch | One sample, several samples from one prompt, distinct prompts with unequal lengths | A slice loses contiguity, masks broadcast incorrectly, one item's conditioning leaks into another |
| Guidance | Disabled, enabled with different positive and negative lengths, embedded guidance if supported | Two sequential passes with different guards, a doubled batch, or changed numerical scaling |
| Image | Common square, wide or tall, upper practical resolution | Different attention dispatch, tiling seams, excess decode memory |
| Editing and control | Fixed source and mask, reference inputs, a mixed batch only where valid | Source drift, edits outside the mask, conditioning applied to the wrong sample |
| Video | Short and long valid frame counts, a second aspect ratio, a decode chunk boundary, conditioned first frame | Excess temporal padding, dropped frames, flicker, motion changes or seams |
| Audio | Short and long valid durations, a codec or chunk boundary, channel layout and conditioning | Changed sample count or rate, clipping, discontinuities or channel swaps |
| Staged pipelines | Base and refiner, multiple denoisers, prior and decoder, or streaming stages | Missing handoff cost, reused state, a later stage still falling back to eager |

Use a separate A→B→A request sequence to test a long-lived pipeline. Look for new graphs, cache growth, stale states and altered outputs when returning to A. Keep those samples separate from the isolated workload table. For memory limits report OOMs, peak allocation and the effects of tiling, slicing or offload on speed and quality.

## Make comparisons meaningful

1. Save an eager reference and a repeated eager control. Use a small fixed set of prompts and seeds across scenarios. Include tasks with unambiguous requirements such as text spelling, object count, preservation of a masked region or temporal order. A single seed is a smoke test.
2. Recreate all random streams per request, including per-sample generators and stochastic scheduler noise. When the pipeline supports it, replay identical initial latents in a separate diagnostic. Determine whether the pipeline scales or mutates supplied latents. Avoid changing the normal timing path just to force equality.
3. For a changed operator, replay real shapes, values, masks and strides. Check shape, dtype, device, finite values, max and mean error against the stock operator, plus a higher-precision reference where useful. Test batch one and larger batches. For a mismatch compare conditioning, early and late predictions on **the same incoming latent**, scheduler output, and decoded output to locate the first divergence.
4. Evaluate the final result. Derive tolerances from the agreed quality target, dtype and observed control variability. Distinguish exact matches, tolerable numerical drift and semantic changes. If there is no agreed tolerance, show the differences and avoid declaring equivalence on one score.

## Show the evidence

- **Images and edits** — Pair original and candidate at identical dimensions. Inspect details, text, identity, fine edges and unchanged regions. Use pixel errors or SSIM for aligned outputs and a feature similarity measure for semantics if useful.
- **Video** — Align frames by timestamp and inspect short clips at the same frame rate, including transitions and chunk boundaries. Check motion, consistency and conditioning over time. Per-frame similarity can miss flicker.
- **Audio** — Match sample rate, channel order, duration and alignment. Check peaks, clipping, waveform and spectral error and, when possible, review the same excerpt for artifacts. Document any gain or alignment adjustment. For streaming check chunk continuity.
- **Other outputs** — Check the model's task-specific invariants in the delivered format. Evaluate both modalities and their alignment for joint generation.

Use a compact side-by-side comparison of the same request for each setup. Identify the prompt or input ID, seed and exact setup. Keep full-resolution originals for inspection and distinguish previews from evaluation inputs. State the number of examples, any failures and any missing review. Keep private conditioning data and generated artifacts local unless sharing is authorized.
