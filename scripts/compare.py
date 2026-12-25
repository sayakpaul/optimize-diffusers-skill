"""Compare matched workload JSON files from the measurement guide."""

import argparse
import json
import math
import statistics
from pathlib import Path


def read_run(path):
    run = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(run["match"], dict) or not run["match"]:
        raise ValueError(f"{path} needs a nonempty match dictionary")
    if run["strict_first_call"] is not True:
        raise ValueError(f"{path} did not check recompilation from the first call")
    for key in ("warmup_s", "wall_s"):
        samples = run[key]
        if not samples or not all(math.isfinite(t) and t > 0 for t in samples):
            raise ValueError(f"{path} needs positive finite samples in {key}")
    events = run["compile_events"]
    if len(events) != len(run["warmup_s"]) + len(run["wall_s"]) or not all(isinstance(e, list) for e in events):
        raise ValueError(f"{path} needs a compile event list for every call")
    for call, ids in enumerate(events[1:], start=2):
        if ids:
            raise ValueError(f"{path} compiled again on call {call} ({ids})")
    return run


def table(directories, details):
    names = [d.name for d in directories]
    if len(names) != len(set(names)):
        raise ValueError("Use distinct setup directory names")
    cases = sorted(p.name for p in directories[0].glob("*.json"))
    if not cases:
        raise ValueError(f"No JSON records in {directories[0]}")
    for directory in directories[1:]:
        difference = set(cases) ^ {p.name for p in directory.glob("*.json")}
        if difference:
            raise ValueError(f"Workload files differ in {directory} ({sorted(difference)})")

    rows = [["Workload", *names, "Speedup"], ["---", *(["---:"] * (len(names) + 1))]]
    stats = [
        ["Workload", "Setup", "First (s)", "Warmups", "Runs", "Min (s)", "Max (s)", "Peak (GiB)"],
        ["---", "---", *(["---:"] * 6)],
    ]
    caches, workers = set(), set()
    for filename in cases:
        case = Path(filename).stem
        records = [read_run(d / filename) for d in directories]
        medians = []
        for name, run in zip(names, records):
            if run["match"] != records[0]["match"]:
                raise ValueError(f"Unmatched conditions for {case} in {name}")
            worker = (run.get("host", ""), run["pid"])
            if worker in workers:
                raise ValueError(f"Repeated worker ID for {case} in {name}. Check process isolation")
            workers.add(worker)
            cache = run["inductor_cache"]
            if not cache or cache in caches:
                raise ValueError(f"Missing or reused Inductor cache for {case} in {name}")
            caches.add(cache)
            warm, wall = run["warmup_s"], run["wall_s"]
            medians.append(statistics.median(wall))
            if details:
                stats.append(
                    [
                        case,
                        name,
                        f"{warm[0]:.4g}",
                        str(len(warm)),
                        str(len(wall)),
                        f"{min(wall):.4g}",
                        f"{max(wall):.4g}",
                        f"{run['peak_gib']:.3f}",
                    ]
                )
        best = min(medians)
        cells = [f"**{t:.4g}**" if t == best else f"{t:.4g}" for t in medians]
        rows.append([case, *cells, f"{medians[0] / medians[-1]:.2f}×"])

    print("Median seconds per request after warmup. Speedup compares the first setup with the last.\n")
    for group in [rows, stats] if details else [rows]:
        for row in group:
            print("| " + " | ".join(cell.replace("|", r"\|") for cell in row) + " |")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path, help="One directory per setup, baseline first")
    parser.add_argument(
        "--details", action="store_true", help="Also show first request, sample counts, range and peak"
    )
    args = parser.parse_args()
    if len(args.directories) < 2:
        parser.error("Supply at least two setups")
    try:
        table(args.directories, args.details)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(f"Cannot compare records ({error})")
