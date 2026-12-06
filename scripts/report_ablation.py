"""The ablation (v20.4, OURS_VERSIONS "Ablation"): each arm of the full round's model against the
model itself on the same questions, and the fairness arm (M4's evidence read by ours' answer
step) against M4 and the model. Read-only on every bank: ours_v20_ablation (one directory per
arm), ours_v20_full (the model), p11_full (M4 under Llama). An arm not yet run is left out.

  table  ABLATION.csv and .md into --out. Per benchmark and system: F1 with its 95 % interval
         (NarrativeQA also by story), the change against the model, EM, the official HotpotQA F1
         or NarrativeQA's ROUGE-L, retrieval (set-F1, hit@5, MAP@10), refusals, LLM calls,
         evidence tokens and question time. Beside the arms: how much of each arm's input is its
         comparator's (the evidence, and the reader's first answer: an answer-step arm reads the
         model's evidence, the fairness arm M4's), and two arms derived from the model's own rows
         (descriptive): no re-asking (a re-asked question left at its refusal) and no cut (the
         reader's answer as it gave it), which the greedy model's rows determine.
  stats  STATS_ABLATION.txt into --out. The grid's paired tests (sign-flip permutation and
         percentile bootstrap, 10,000 each, seed 12345; Holm within each family; two-sided). The
         declared families (ADDENDUM 10): HotpotQA answer F1, the model against each removal
         (m = the removals run, of 10), and the fairness arm: against M4 (ours' answer step on
         M4's evidence) and the model against it (ours' evidence under ours' answer step), on
         HotpotQA and on NarrativeQA by story (m = 4). Exploratory: MAP@10 and retrieval set-F1,
         the model against each retrieval arm (m = 2 x the retrieval arms run, of 7).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import report_full as rf
from scripts.report_ours import ALPHA, N_PERM, SEED, clustered_family, story_of

# The ten removals, the answer step's last, then the fairness arm (ours/config.py ABLATIONS).
REMOVALS = ("no_decomposition", "no_views", "no_reranker", "no_tree", "no_sections", "no_bm25",
            "m4_embedder", "no_reasoning", "no_reask", "no_cut")
RETRIEVAL_ARMS = REMOVALS[:7]
FAIRNESS = "m4_evidence"
ARMS = REMOVALS + (FAIRNESS,)
# Arms whose evidence is the model's (they change the answer step only), and the fairness arm's,
# which is M4's.
SAME_EVIDENCE_AS_MODEL = ("no_reasoning", "no_reask", "no_cut")
DERIVED = ("no_reask (derived)", "no_cut (derived)")
MODEL, M4 = "model", "M4"
REFUSAL = "No answer available."

CSV_COLUMNS = ("benchmark", "system", "n", "f1", "f1_lo", "f1_hi", "f1_story_lo", "f1_story_hi",
               "delta_vs_model", "em", "official_f1", "rouge_l", "retrieval_f1", "hit5", "map10",
               "refused", "llm_calls", "evidence_tokens_median", "question_hours", "same_evidence",
               "same_first_answer")


# --- the banks -----------------------------------------------------------------------------------


def arm_rows(bank: Path, arm: str, benchmark: str, expected: set) -> dict | None:
    """query id -> row of an arm's cell, None when the arm has not run it; refuses rows of
    another arm, of two codes, or another question set."""
    path = Path(bank) / arm / f"{benchmark}_OURS_{rf.SPLITS[benchmark]}.jsonl"
    if not path.exists():
        return None
    rows = rf.cell_rows(Path(bank) / arm, benchmark, "OURS", expected)
    arms = {r["metadata"].get("ours_ablation") for r in rows.values()}
    codes = {r["metadata"].get("ours_code") for r in rows.values()}
    if arms != {arm}:
        raise SystemExit(f"[report] REFUSED: {path} holds rows of {sorted(map(str, arms))}, not of {arm}")
    if len(codes) != 1:
        raise SystemExit(f"[report] REFUSED: {path} holds rows of {len(codes)} codes")
    return rows


def derived_answer(arm: str):
    """The answer a derived arm gives on a model's row."""
    from ours.model import is_notes

    if arm == "no_reask (derived)":
        return lambda r: REFUSAL if r["metadata"]["ours_reasked"] else r["predicted_answer"]
    def no_cut(r):
        reply = r["metadata"]["ours_reader_answer"]
        return REFUSAL if is_notes(reply) else reply
    return no_cut


def load(ablation: Path, ours: Path, p11: Path, benchmark: str, qs: dict, loader):
    """(system -> per-question measures, system -> rows) for one benchmark: the model, M4, every
    arm run on it, and the derived arms."""
    from src.eval.scorers.unanswerable import is_abstention

    expected = set(qs)
    rows = {MODEL: rf.cell_rows(ours, benchmark, "OURS", expected),
            M4: rf.cell_rows(p11, benchmark, "M4", expected)}
    for arm in ARMS:
        found = arm_rows(ablation, arm, benchmark, expected)
        if found is not None:
            rows[arm] = found
    cells = {system: rf.measures(benchmark, r, qs, loader) for system, r in rows.items()}
    for arm in DERIVED:
        answer_of = derived_answer(arm)
        cells[arm] = rf.measures(benchmark, rows[MODEL], qs, loader, answer_of=answer_of)
        for qid, m in cells[arm].items():
            m["refused"] = float(is_abstention(answer_of(rows[MODEL][qid])))
    return cells, rows


# --- the table -----------------------------------------------------------------------------------


def _share_equal(rows_a: dict, rows_b: dict, read) -> float:
    return float(np.mean([read(rows_a[q]) == read(rows_b[q]) for q in rows_a]))


def table_rows(benchmark: str, cells: dict, rows: dict) -> list[dict]:
    """One row per system: its measures, its change against the model, and how much of its input
    is its comparator's."""
    rng = np.random.default_rng(rf.SEED)
    model_f1 = rf.scores(cells[MODEL], "f1")
    out = []
    for system, cell in cells.items():
        f1 = np.array([m["f1"] for m in cell.values()])
        lo, hi = rf.bootstrap_ci(f1, rng)
        line = {"benchmark": benchmark, "system": system, "n": len(f1), "f1": float(f1.mean()),
                "f1_lo": lo, "f1_hi": hi,
                "delta_vs_model": float(np.mean([cell[q]["f1"] - model_f1[q] for q in cell])),
                "em": float(np.mean([m["em"] for m in cell.values()]))}
        if benchmark == "narrativeqa_test":
            from scripts.report_ours import cluster_bootstrap_ci

            keys = sorted(cell)
            line["f1_story_lo"], line["f1_story_hi"] = cluster_bootstrap_ci(
                np.array([cell[k]["f1"] for k in keys]), [story_of(k) for k in keys], rng)
            line["rouge_l"] = float(np.mean([m["rouge_l"] for m in cell.values()]))
        else:
            for key in ("official_f1", "retrieval_f1", "hit5", "map10"):
                line[key] = float(np.mean([m[key] for m in cell.values()]))
        refused = [m["refused"] for m in cell.values() if m["refused"] is not None]
        line["refused"] = float(np.mean(refused)) if refused else None
        if system in rows:
            r = rows[system]
            line["llm_calls"] = (float(np.mean([x["metadata"]["ours_n_llm_calls"] for x in r.values()]))
                                 if system != M4 else 1.0)
            line["evidence_tokens_median"] = float(np.median([x["evidence_tokens"] for x in r.values()]))
            line["question_hours"] = sum(x["latency_s"] for x in r.values()) / 3600
            comparator = M4 if system == FAIRNESS else MODEL
            if system not in (MODEL, M4):
                line["same_evidence"] = _share_equal(r, rows[comparator],
                                                     lambda x: x["metadata"].get("packed_ids"))
                if system in SAME_EVIDENCE_AS_MODEL:
                    line["same_first_answer"] = _share_equal(
                        r, rows[MODEL], lambda x: x["metadata"].get("ours_first_answer"))
        out.append(line)
    return out


def write_table(lines: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "ABLATION.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for line in lines:
            writer.writerow({k: line.get(k, "") for k in CSV_COLUMNS})
    fmt = rf._fmt
    md = ["# The ablation: the full round's model, a part at a time", "",
          "Ours (Llama-3.1-8B-Instruct, the full round's model) with one part taken out per arm, on the same "
          "questions as the model; the fairness arm reads M4's own evidence with ours' answer step. "
          "Δ = arm − model. The derived arms are read from the model's own rows (descriptive). "
          "'same evidence': the share of questions whose evidence is the comparator's (the model's; for the "
          "fairness arm, M4's).", ""]
    for benchmark, title in (("hotpotqa_full", "HotpotQA dev, distractor (7,405)"),
                             ("narrativeqa_test", "NarrativeQA test (10,557)")):
        mine = [x for x in lines if x["benchmark"] == benchmark]
        if not mine:
            continue
        extra = ("official F1", "retrieval F1", "hit@5", "MAP@10") if benchmark == "hotpotqa_full" else ("ROUGE-L",)
        md += [f"## {title}", "",
               "| system | n | F1 | 95 % CI | Δ vs model | EM | " + " | ".join(extra)
               + " | refused | LLM calls | evidence tokens | question hours | same evidence | same first answer |",
               "|---" * (14 + len(extra)) + "|"]
        for x in mine:
            ci = f"[{fmt(x['f1_lo'])}, {fmt(x['f1_hi'])}]"
            if benchmark == "narrativeqa_test":
                ci += f"; stories [{fmt(x['f1_story_lo'])}, {fmt(x['f1_story_hi'])}]"
                cols = [fmt(x.get("rouge_l"))]
            else:
                cols = [fmt(x.get(k)) for k in ("official_f1", "retrieval_f1", "hit5", "map10")]
            md.append("| " + " | ".join([x["system"], str(x["n"]), fmt(x["f1"]), ci,
                                          f"{x['delta_vs_model']:+.4f}", fmt(x["em"]), *cols,
                                          fmt(x.get("refused"), 3), fmt(x.get("llm_calls"), 2),
                                          fmt(x.get("evidence_tokens_median"), 0), fmt(x.get("question_hours"), 1),
                                          fmt(x.get("same_evidence"), 3), fmt(x.get("same_first_answer"), 3)]) + " |")
        md.append("")
    (out / "ABLATION.md").write_text("\n".join(md), encoding="utf-8")


# --- statistics ----------------------------------------------------------------------------------


def families(cells: dict) -> dict:
    """(title, tests, cluster function per test) per family; only the arms that have run."""
    hq, nqa = cells.get("hotpotqa_full", {}), cells.get("narrativeqa_test", {})
    removals = [a for a in REMOVALS if a in hq]
    retrieval = [a for a in RETRIEVAL_ARMS if a in hq]
    out = {"removals": (f"Declared (ADDENDUM 10): HotpotQA answer F1, the model against each removal "
                        f"(Holm m = {len(removals)} of 10; delta = model - arm)",
                        [(f"hotpotqa_full answer: model vs {a}", rf.scores(hq[a], "f1"), rf.scores(hq[MODEL], "f1"), None)
                         for a in removals], [None] * len(removals))}
    fair_tests, fair_clusters = [], []
    for benchmark, cell, cluster in (("hotpotqa_full", hq, None), ("narrativeqa_test", nqa, story_of)):
        if FAIRNESS not in cell:
            continue
        fair_tests += [(f"{benchmark} answer: M4 evidence + ours' step vs M4", rf.scores(cell[M4], "f1"),
                        rf.scores(cell[FAIRNESS], "f1"), None),
                       (f"{benchmark} answer: model vs M4 evidence + ours' step", rf.scores(cell[FAIRNESS], "f1"),
                        rf.scores(cell[MODEL], "f1"), None)]
        fair_clusters += [cluster, cluster]
    out["fairness"] = (f"Declared (ADDENDUM 10): the fairness arm, ours' answer step on M4's evidence "
                       f"(Holm m = {len(fair_tests)} of 4)", fair_tests, fair_clusters)
    out["retrieval"] = (f"Exploratory: HotpotQA retrieval, the model against each retrieval arm "
                        f"(Holm m = {2 * len(retrieval)} of 14)",
                        [(f"hotpotqa_full {name}: model vs {a}", rf.scores(hq[a], key), rf.scores(hq[MODEL], key), None)
                         for name, key in (("map10", "map10"), ("retrieval", "retrieval_f1")) for a in retrieval],
                        [None] * (2 * len(retrieval)))
    return {k: v for k, v in out.items() if v[1]}


def stats(cells: dict, out: Path) -> list[dict]:
    """Every family per question, then the fairness family with NarrativeQA by story."""
    fams = families(cells)
    rng = np.random.default_rng(SEED)
    per_question = {k: rf.run_family(tests, rng, directional=False) for k, (_, tests, _) in fams.items()}
    cluster_rng = np.random.default_rng(SEED)
    clustered = {k: clustered_family(per_question[k], [(*t, cl) for t, cl in zip(tests, cls)], cluster_rng,
                                     directional=False)
                 for k, (_, tests, cls) in fams.items() if any(cl is not None for cl in cls)}
    lines = ["The ablation's statistics: the full round's model (Llama-3.1-8B-Instruct, e77ef1d48101c109) against "
             "each arm on the same questions. Sign-flip permutation and percentile bootstrap, "
             f"{N_PERM:,} each, seed {SEED}; Holm within each family; two-sided; alpha {ALPHA}. "
             "SUPPORTED: a difference (p_holm < alpha and the CI excludes zero), its sign the delta's.", ""]
    for k, (title, *_rest) in fams.items():
        lines += [f"=== {title}: per question ===",
                  f"{'comparison':58s} {'n':>6s} {'delta':>8s} {'SD':>7s} {'MDE':>7s} {'95% CI':>19s} "
                  f"{'p':>7s} {'p_holm':>7s}  verdict"]
        for r in per_question[k]:
            lines.append(f"{r['name']:58s} {r['n']:6d} {r['delta']:+8.4f} {r['sd']:7.4f} {r['mde']:7.4f} "
                         f"[{r['lo']:+.4f},{r['hi']:+.4f}] {r['p']:7.4f} {r['p_holm']:7.4f}  {r['verdict']}")
        lines.append("")
    for k, rows in clustered.items():
        lines += [f"=== {fams[k][0]}: NarrativeQA by story (355 stories, SE cluster-robust), HotpotQA per question "
                  "(read NarrativeQA here) ===",
                  f"{'comparison':58s} {'level':>8s} {'n':>6s} {'groups':>6s} {'delta':>8s} {'SE':>7s} "
                  f"{'deff':>6s} {'MDE':>7s} {'95% CI':>19s} {'p':>7s} {'p_holm':>7s}  verdict"]
        for r in rows:
            lines.append(f"{r['name']:58s} {r['level']:>8s} {r['n']:6d} {r['n_clusters']:6d} {r['delta']:+8.4f} "
                         f"{r['se']:7.4f} {r['deff']:6.2f} {r['mde']:7.4f} [{r['lo']:+.4f},{r['hi']:+.4f}] "
                         f"{r['p']:7.4f} {r['p_holm']:7.4f}  {r['verdict']}")
        lines.append("")
    text = "\n".join(lines)
    out.mkdir(parents=True, exist_ok=True)
    (out / "STATS_ABLATION.txt").write_text(text, encoding="utf-8")
    print(text)
    return [r for k in fams for r in per_question[k] + clustered.get(k, [])]


# --- CLI -----------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("table", "stats", "both"))
    ap.add_argument("--ablation", type=Path, required=True, help=".../outputs/ours_v20_ablation")
    ap.add_argument("--ours", type=Path, required=True, help=".../outputs/ours_v20_full (the model)")
    ap.add_argument("--p11", type=Path, required=True, help=".../outputs/p11_full (M4 under Llama)")
    ap.add_argument("--out", type=Path, default=None, help="Where the report goes (default: the ablation's bank).")
    args = ap.parse_args()
    out = args.out or args.ablation
    cells, lines = {}, []
    for benchmark in ("hotpotqa_full", "narrativeqa_test"):
        if benchmark == "narrativeqa_test" and not (args.ablation / FAIRNESS / "narrativeqa_test_OURS_test.jsonl").exists():
            continue
        qs, loader = rf.questions(benchmark)
        cells[benchmark], rows = load(args.ablation, args.ours, args.p11, benchmark, qs, loader)
        lines += table_rows(benchmark, cells[benchmark], rows)
    if args.command in ("table", "both"):
        write_table(lines, out)
        print(f"[report] ABLATION.csv and .md -> {out}")
    if args.command in ("stats", "both"):
        stats(cells, out)


if __name__ == "__main__":
    main()
