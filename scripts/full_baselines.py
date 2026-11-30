"""The baselines on the full round: M1-M4, as preregistered, each with its own prompt, on
NarrativeQA's test split and HotpotQA's whole dev set (distractor), under the matrix's two readers.

  cell  one cell: the runner's own command (--system, --benchmark, the benchmark's split,
        --generator, --resume), as every banked matrix cell was run, into the reader's full bank
        (p11_full: Llama-3.1-8B, p10_full: Qwen2.5-7B). Rows on the VM's disk, copied to Drive
        every 5 minutes; a finished cell is skipped, never run again. Refuses another benchmark,
        system or bank, a cache other than cache_baselines_full, a reader the hub no longer serves
        at the revision the matrix ran, and rows of another cell.

An M4 cell must build every tree it reads (the cold-tree gate). A session that ends mid-cell
leaves the tree of the unit it was interrupted on complete on disk, and the gate then refuses;
the README's remedy is to delete that directory, the rebuild being deterministic under the
pinned stack. Before each M4 pass this does exactly that, for the units with questions still to
answer, inside cache_baselines_full only, and names what it cleared.

The cache is the baselines' own: M4's banked cache holds the registered units' trees (warm, so
the gate would refuse), and cache_ours_full holds the trees ours built with the reader."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dev_ours import FULL_BENCHMARKS, _copy_whole, kept_on_drive, split_of

# One bank per reader, as the matrix's p11 (Llama) and p10 (Qwen).
BANKS = {"p11_full": "meta-llama/Llama-3.1-8B-Instruct", "p10_full": "Qwen/Qwen2.5-7B-Instruct"}
# The revision every banked cell of each column records (docs/MATRIX.csv, generator_revision).
MATRIX_REVISIONS = {"meta-llama/Llama-3.1-8B-Instruct": "0e9e39f249a16976918f6564b8830bc894c89659",
                    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28"}
SYSTEMS = ("M1", "M2", "M3", "M4")
BASELINE_CACHE = "cache_baselines_full"


def runner_config(generator: str):
    """The config the runner builds under --generator: reader and M4's summariser both the reader."""
    from src.config import HarnessConfig

    cfg = HarnessConfig()
    return replace(cfg, generation=replace(cfg.generation, model=generator),
                   m4=replace(cfg.m4, summary_model=generator))


def baseline_cache() -> Path:
    """The cache the full round's baseline cells use; refuse any other."""
    from src import paths

    cache = paths.cache_dir()
    if cache.name != BASELINE_CACHE:
        raise SystemExit(f"[baselines] REFUSED: the cache is {cache}. The baselines' full cells use a cache "
                         f"of their own: set THESIS_CACHE_DIR to .../thesis_rag/{BASELINE_CACHE} (M4's banked "
                         "cache holds the registered units' trees; cache_ours_full holds ours')")
    return cache


def check_revision(generator: str) -> None:
    """The hub must serve the reader at the revision the matrix ran."""
    from huggingface_hub import HfApi

    served = HfApi().model_info(generator).sha
    if served != MATRIX_REVISIONS[generator]:
        raise SystemExit(f"[baselines] REFUSED: the hub serves {generator} at {served}; the matrix ran "
                         f"{MATRIX_REVISIONS[generator]}")


def done_ids(rows_path: Path) -> set:
    """The questions a cell's rows already answer; a torn last line counts as not answered."""
    done = set()
    if not Path(rows_path).exists():
        return done
    for line in Path(rows_path).read_text(encoding="utf-8").splitlines():
        try:
            done.add(str(json.loads(line)["query_id"]))
        except (ValueError, KeyError):
            continue
    return done


def clear_interrupted(benchmark: str, generator: str, rows_path: Path) -> list:
    """Delete the complete M4 tree of every unit with questions still to answer, inside the
    baselines' cache, and return the directories cleared. Only an interrupted pass of this very
    cell can have built them: the key carries the reader, and no other cell uses this cache."""
    from src.eval.runner import BENCHMARK_REGISTRY, SYSTEM_REGISTRY
    from src.retrievers.m4_raptor import M4_SUBSTRATE_NAMESPACE

    root = (baseline_cache() / M4_SUBSTRATE_NAMESPACE).resolve()
    done = done_ids(rows_path)
    m4 = SYSTEM_REGISTRY["M4"](config=runner_config(generator))
    cleared = []
    for unit in BENCHMARK_REGISTRY[benchmark]().iter_eval_units(split=split_of(benchmark)):
        if all(str(q.query_id) in done for q in unit.queries):
            continue
        path = m4.substrate_warm_path(unit.corpus)
        if not path:
            continue
        if root not in Path(path).resolve().parents:
            raise SystemExit(f"[baselines] REFUSED: {path} is outside {root}")
        shutil.rmtree(path)
        cleared.append(path)
        print(f"[baselines] {unit.corpus_id}: questions left to answer and a tree on disk from an "
              f"interrupted pass; cleared {path}", flush=True)
    return cleared


def refuse_other_cell(rows_path: Path, system: str, benchmark: str) -> None:
    """A cell's rows are only ever resumed by that cell."""
    if not Path(rows_path).exists():
        return
    with Path(rows_path).open(encoding="utf-8") as f:
        first = f.readline()
    try:
        row = json.loads(first)
    except ValueError:
        return
    if (row.get("system_id"), row.get("benchmark")) != (system, benchmark):
        raise SystemExit(f"[baselines] REFUSED: {rows_path} holds rows of {row.get('system_id')} on "
                         f"{row.get('benchmark')}, not {system} on {benchmark}")


def cell(system: str, benchmark: str, bank: Path, local_dir: Path | None = None, run=None,
         check_hub=check_revision, clear=clear_interrupted) -> None:
    """One baseline cell of the full round, through the runner's own command."""
    bank = Path(bank)
    if benchmark not in FULL_BENCHMARKS:
        raise SystemExit(f"[baselines] REFUSED: the full round's benchmarks are {', '.join(FULL_BENCHMARKS)}, "
                         f"not {benchmark}")
    if system not in SYSTEMS:
        raise SystemExit(f"[baselines] REFUSED: the baselines are {', '.join(SYSTEMS)}, not {system}")
    if bank.name not in BANKS:
        raise SystemExit(f"[baselines] REFUSED: {bank} is not p11_full or p10_full")
    generator = BANKS[bank.name]
    baseline_cache()
    check_hub(generator)
    split = split_of(benchmark)
    out = bank / f"{benchmark}_{system}_{split}.jsonl"
    summary = out.with_suffix(".summary.json")
    if summary.exists():
        print(f"[baselines] {bank.name}/{out.stem}: complete; a cell runs once")
        return
    run = run or subprocess.run
    bank.mkdir(parents=True, exist_ok=True)
    with kept_on_drive(out, local_dir) as rows_path:
        refuse_other_cell(rows_path, system, benchmark)
        if system == "M4":
            clear(benchmark, generator, rows_path)
        command = [sys.executable, "-m", "src.eval.runner", "--system", system, "--benchmark", benchmark,
                   "--split", split, "--generator", generator, "--output", str(rows_path), "--resume"]
        print("[baselines] " + " ".join(command), flush=True)
        code = run(command, cwd=str(Path(__file__).resolve().parents[1])).returncode
        if code:
            raise SystemExit(f"[baselines] {out.stem}: the runner exited {code}; the rows so far are kept "
                             "for --resume")
    if rows_path != out:
        _copy_whole(rows_path.with_suffix(".summary.json"), summary)
    print(f"[baselines] {bank.name}/{out.stem}: complete, rows and summary in {bank}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("cell", help="One baseline cell of the full round.")
    c.add_argument("--system", required=True, choices=SYSTEMS)
    c.add_argument("--benchmark", required=True, choices=FULL_BENCHMARKS)
    c.add_argument("--bank", type=Path, required=True, help=".../outputs/p11_full (Llama) or .../outputs/p10_full (Qwen)")
    c.add_argument("--local-dir", type=Path, default=None,
                   help="Write rows here and copy them to Drive every 5 minutes.")
    args = ap.parse_args()
    cell(args.system, args.benchmark, args.bank, args.local_dir)


if __name__ == "__main__":
    main()
