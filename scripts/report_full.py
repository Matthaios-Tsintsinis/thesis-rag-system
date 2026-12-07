"""The full round (OURS_VERSIONS "Full splits", 2026-11-20 on): ours against M1-M4 on every
question of NarrativeQA's test split and of HotpotQA's dev set (distractor). Read-only on every
bank: ours_v20_full (ours, Llama), p11_full (the baselines, Llama), p10_full (the baselines, Qwen).

  table  COMPARISON_FULL.csv and .md into --out. Per benchmark, reader and system: the answer
         measures (NarrativeQA: token-F1 with a question and a story interval, EM, ROUGE-L at
         AllenNLP's NarrativeQA configuration; HotpotQA: F1 and EM as scored, and as the official
         evaluator scores them), HotpotQA's retrieval (sentence set-F1, hit@5, MAP@10), refusals,
         evidence and question time; ours' plain answer (the baselines' prompt on ours' evidence)
         beside its final one. HotpotQA again on its untouched 6,105 (outside the registered 1,000
         and development's draw a), the registered 1,000, draw a's 300, without its three empty
         corpora, and by question type; NarrativeQA by kind.
  stats  STATS_FULL.txt into --out. Ours against M1-M4 under the same reader (Llama), paired, the
         grid's tests (sign-flip permutation, percentile bootstrap, 10,000 each, seed 12345, Holm).
         NarrativeQA per question, the registered test, which decides (ADDENDUM 9), and by story
         beside it with equal weight (the questions of a story resampled and sign-flipped together,
         the SE cluster-robust), with the count of verdicts the two tests share; HotpotQA per
         question (a corpus per question). The declared comparison carried over (NarrativeQA
         answer, ours vs M2, directional); the exploratory family (ours vs M1-M4 on four measures, Holm m = 16); ours'
         plain answer against M2-M4 (the evidence under one prompt, Holm m = 6); HotpotQA's
         family again on the untouched 6,105 (Holm m = 12).

Ours under Qwen comes from the generator sweep; until then the Qwen column has no ours row.
"""

from __future__ import annotations

import argparse
import csv
import re
import string
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dev_ours import read_rows
from scripts.report_ours import (
    ALPHA,
    MDE_Z,
    N_BOOT,
    N_PERM,
    SEED,
    clustered_family,
    judge,
    paired_keys,
    story_of,
)

LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
QWEN = "Qwen/Qwen2.5-7B-Instruct"
SPLITS = {"narrativeqa_test": "test", "hotpotqa_full": "validation"}
COUNTS = {"narrativeqa_test": 10557, "hotpotqa_full": 7405}
SYSTEMS = ("M1", "M2", "M3", "M4")
# The three dev questions whose every document is under the baselines' 200-character filter
# (OURS_VERSIONS "Full round — the baselines' cells"): M2-M4 read nothing on them.
EMPTY_CORPORA = frozenset({"5a774c0155429966f1a36ce2", "5a89e95c5542992e4fca8474",
                           "5ab6d04c554299710c8d1f70"})
# Draws per pass of the permutation and the bootstrap: the same stream as one draw of 10,000
# (numpy fills a (k, n) draw row by row), a fraction of the memory on 10,557 questions.
CHUNK = 500


# --- the official HotpotQA evaluator, transcribed ----------------------------------------------
# official: hotpot_evaluate_v1.py::normalize_answer, f1_score, exact_match_score @ 36358534
# (hotpotqa/hotpot master). The harness's scorer adds the declared NFKC fold (METHODS §C.11);
# this column is the script's own, without it.


def official_normalize(s: str) -> str:
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def official_f1(prediction: str, ground_truth: str) -> float:
    normalized_prediction = official_normalize(prediction)
    normalized_ground_truth = official_normalize(ground_truth)
    if (normalized_prediction in ["yes", "no", "noanswer"]
            and normalized_prediction != normalized_ground_truth):
        return 0.0
    if (normalized_ground_truth in ["yes", "no", "noanswer"]
            and normalized_prediction != normalized_ground_truth):
        return 0.0
    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return 2 * precision * recall / (precision + recall)


def official_em(prediction: str, ground_truth: str) -> float:
    return float(official_normalize(prediction) == official_normalize(ground_truth))


# --- ROUGE-L as NarrativeQA's papers compute it ------------------------------------------------
# AllenNLP's allennlp_models/rc/tools/narrativeqa.py builds this evaluator and takes the maximum
# over the references (metric_max_over_ground_truths); the scorer of 6de4f7c, removed in the
# reduction (a09312f), and the one that gave ours' 0.3289. Its per-example round(..., 2) is not
# reproduced (a display rounding; declared then). `rouge` (py-rouge) is not in the lockfile: the
# column is computed after the run from the stored answers, on whatever host runs the report.
ALLENNLP_ROUGE_L_CONFIG: dict[str, Any] = {
    "metrics": ["rouge-l"], "max_n": 4, "limit_length": True, "length_limit": 100,
    "length_limit_type": "words", "apply_avg": True, "apply_best": True, "alpha": 0.5,
    "weight_factor": 1.2, "stemming": True,
}
_ROUGE: list = []


def rouge_l(prediction: str, references) -> float:
    """ROUGE-L F at AllenNLP's NarrativeQA configuration, the maximum over the references;
    an empty prediction scores 0."""
    if not _ROUGE:
        import rouge

        _ROUGE.append(rouge.Rouge(**ALLENNLP_ROUGE_L_CONFIG))
    if not prediction.strip():
        return 0.0
    return max((float(_ROUGE[0].get_scores(prediction, [g])["rouge-l"]["f"])
                for g in references if g.strip()), default=0.0)


# --- the questions, their golds and subsets --------------------------------------------------


def questions(benchmark: str) -> dict:
    """query id -> the loader's EvalQuery, every question of a full benchmark."""
    from src.eval.runner import BENCHMARK_REGISTRY

    loader = BENCHMARK_REGISTRY[benchmark]()
    out = {str(q.query_id): q for unit in loader.iter_eval_units(split=SPLITS[benchmark])
           for q in unit.queries}
    if len(out) != COUNTS[benchmark]:
        raise SystemExit(f"[report] REFUSED: {benchmark} gives {len(out)} questions, not {COUNTS[benchmark]}")
    return out, loader


def hotpot_subsets() -> dict:
    """The registered 1,000 and development's draw a (300), from their own loaders."""
    from scripts.dev_ours import HeldOutHotpotQA
    from src.eval.hotpotqa import HotpotQABenchmark

    def ids(loader):
        return {str(q.query_id) for u in loader.iter_eval_units(split="validation") for q in u.queries}

    registered, tuning = ids(HotpotQABenchmark()), ids(HeldOutHotpotQA())
    if len(registered) != 1000 or len(tuning) != 300 or registered & tuning:
        raise SystemExit("[report] REFUSED: the registered 1,000 and draw a's 300 are not what they were")
    return {"registered": registered, "tuning": tuning}


# --- per-question measures ----------------------------------------------------------------------


def cell_rows(bank: Path, benchmark: str, system: str, expected: set) -> dict:
    """query id -> row of one cell; refuses another cell's rows or another question set."""
    path = Path(bank) / f"{benchmark}_{system}_{SPLITS[benchmark]}.jsonl"
    rows = read_rows(path)
    by_id = {str(r["query_id"]): r for r in rows}
    if len(by_id) != len(rows) or set(by_id) != expected:
        raise SystemExit(f"[report] REFUSED: {path} does not hold each question once")
    if any((r["system_id"], r["benchmark"]) != (system, benchmark) for r in rows):
        raise SystemExit(f"[report] REFUSED: {path} holds rows of another cell")
    return by_id


def measures(benchmark: str, rows: dict, qs: dict, loader, *, answer_of=None) -> dict:
    """query id -> the cell's measures on that question. answer_of picks the answer scored (ours'
    plain answer); by default the row's own score is read, never recomputed."""
    from src.eval.scorers.extractive import normalize_qasper_answer

    out = {}
    for qid, r in rows.items():
        q = qs[qid]
        refs = [g.free_form for g in q.gold_answers]
        answer = r["predicted_answer"] if answer_of is None else answer_of(r)
        f1 = r["answer"]["value"] if answer_of is None else loader.score_answer(answer, q).value
        m = {"f1": float(f1), "refused": float(bool(r["answer"]["metadata"].get("abstained")))
             if answer_of is None else None,
             "evidence_tokens": r["evidence_tokens"], "latency_s": r["latency_s"]}
        if benchmark == "narrativeqa_test":
            m["em"] = float(any(normalize_qasper_answer(answer) == normalize_qasper_answer(g) for g in refs))
            m["rouge_l"] = rouge_l(answer, refs)
        else:
            m["em"] = (float(r["answer"]["metadata"]["exact_match"]) if answer_of is None
                       else float(loader.score_answer(answer, q).metadata["exact_match"]))
            m["official_f1"] = official_f1(answer, refs[0])
            m["official_em"] = official_em(answer, refs[0])
            retrieval = r["retrieval"]
            m["retrieval_f1"] = float(retrieval["f1"])
            m["hit5"] = float(retrieval["hit_at_k"]["5"])
            m["map10"] = float(retrieval["map_at_k"]["10"])
        out[qid] = m
    return out


def load_all(p11: Path, p10: Path, ours: Path, benchmark: str, qs: dict, loader) -> dict:
    """(reader, system) -> per-question measures; ours and its plain answer under Llama."""
    expected = set(qs)
    cells = {}
    for system in SYSTEMS:
        cells[("Llama", system)] = measures(benchmark, cell_rows(p11, benchmark, system, expected), qs, loader)
    ours_rows = cell_rows(ours, benchmark, "OURS", expected)
    cells[("Llama", "OURS")] = measures(benchmark, ours_rows, qs, loader)
    cells[("Llama", "OURS plain")] = measures(benchmark, ours_rows, qs, loader,
                                              answer_of=lambda r: r["metadata"]["ours_plain_answer"])
    for system in SYSTEMS:
        cells[("Qwen", system)] = measures(benchmark, cell_rows(p10, benchmark, system, expected), qs, loader)
    return cells


# --- tests, memory-light ----------------------------------------------------------------------


def permutation_p(d: np.ndarray, rng, n_perm: int = N_PERM, chunk: int = CHUNK) -> float:
    """report_ours.permutation_p, the same draws, in passes of `chunk` permutations."""
    obs = abs(float(np.mean(d)))
    hits = 0
    for start in range(0, n_perm, chunk):
        signs = rng.choice((-1.0, 1.0), size=(min(chunk, n_perm - start), len(d)))
        hits += int(np.sum(np.abs((signs * d).mean(axis=1)) >= obs))
    return float((hits + 1) / (n_perm + 1))


def bootstrap_ci(d: np.ndarray, rng, n_boot: int = N_BOOT, chunk: int = CHUNK) -> tuple[float, float]:
    """report_ours.bootstrap_ci, the same draws, in passes of `chunk` resamples."""
    means = []
    for start in range(0, n_boot, chunk):
        idx = rng.integers(0, len(d), size=(min(chunk, n_boot - start), len(d)))
        means.append(d[idx].mean(axis=1))
    lo, hi = np.percentile(np.concatenate(means), [2.5, 97.5])
    return float(lo), float(hi)


def run_family(tests, rng, *, directional: bool) -> list[dict]:
    """report_ours.run_family with the memory-light tests: the same numbers."""
    rows = []
    for name, comparator, ours, bar in tests:
        _, d = paired_keys(comparator, ours)
        sd = float(np.std(d, ddof=1))
        lo, hi = bootstrap_ci(d, rng)
        rows.append({"name": name, "n": len(d), "delta": float(np.mean(d)), "sd": sd,
                     "mde": MDE_Z * sd / np.sqrt(len(d)), "lo": lo, "hi": hi,
                     "p": permutation_p(d, rng), "bar": bar})
    return judge(rows, directional=directional)


def scores(cell: dict, measure: str, keep=None) -> dict:
    """query id -> one measure of a cell, on the kept questions."""
    return {q: m[measure] for q, m in cell.items() if keep is None or keep(q)}


# --- table ------------------------------------------------------------------------------------

CSV_COLUMNS = ("benchmark", "subset", "reader", "system", "n", "f1", "f1_lo", "f1_hi", "f1_story_lo",
               "f1_story_hi", "em", "rouge_l", "official_f1", "official_em", "retrieval_f1", "hit5",
               "map10", "refused", "evidence_tokens_median", "question_hours")


def subsets_of(benchmark: str, qs: dict, hotpot: dict | None) -> list:
    """(label, keep) per subset reported."""
    if benchmark == "narrativeqa_test":
        kinds = sorted({q.question_type for q in qs.values()})
        return [("all", None)] + [(k, lambda q, k=k: qs[q].question_type == k) for k in kinds]
    reg, tun = hotpot["registered"], hotpot["tuning"]
    return [("all", None),
            ("untouched", lambda q: q not in reg and q not in tun),
            ("registered", lambda q: q in reg),
            ("tuning (draw a)", lambda q: q in tun),
            ("without the 3 empty corpora", lambda q: q not in EMPTY_CORPORA),
            ("bridge", lambda q: qs[q].question_type == "bridge"),
            ("comparison", lambda q: qs[q].question_type == "comparison")]


def table_rows(benchmark: str, cells: dict, subsets) -> list[dict]:
    out = []
    for label, keep in subsets:
        for (reader, system), cell in cells.items():
            kept = [(q, m) for q, m in cell.items() if keep is None or keep(q)]
            f1 = np.asarray([m["f1"] for _, m in kept])
            row = {"benchmark": benchmark, "subset": label, "reader": reader, "system": system,
                   "n": len(kept), "f1": float(f1.mean())}
            lo, hi = bootstrap_ci(f1, np.random.default_rng(SEED))
            row.update(f1_lo=lo, f1_hi=hi)
            if benchmark == "narrativeqa_test":
                from scripts.report_ours import cluster_bootstrap_ci

                slo, shi = cluster_bootstrap_ci(f1, [story_of(q) for q, _ in kept], np.random.default_rng(SEED))
                row.update(f1_story_lo=slo, f1_story_hi=shi)
            for key in ("em", "rouge_l", "official_f1", "official_em", "retrieval_f1", "hit5", "map10"):
                if key in kept[0][1]:
                    row[key] = float(np.mean([m[key] for _, m in kept]))
            if kept[0][1]["refused"] is not None:
                row["refused"] = float(np.mean([m["refused"] for _, m in kept]))
                row["evidence_tokens_median"] = float(np.median([m["evidence_tokens"] for _, m in kept]))
                row["question_hours"] = sum(m["latency_s"] for _, m in kept) / 3600
            out.append(row)
    return out


def _fmt(v, digits=4):
    if v is None or v == "":
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def write_table(rows: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "COMPARISON_FULL.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in CSV_COLUMNS})
    lines = ["# The full round: ours against M1-M4", "",
             "Every question of NarrativeQA's test split (10,557, 355 stories) and HotpotQA's dev set "
             "(distractor, 7,405). Ours: Llama-3.1-8B-Instruct, code e77ef1d48101c109 (round 2's model). "
             "Baselines as preregistered, each with its own prompt, under both readers. 95 % intervals: "
             "percentile bootstrap over questions; NarrativeQA also over stories. Ours under Qwen comes "
             "from the generator sweep.", ""]
    for benchmark in SPLITS:
        main = [r for r in rows if r["benchmark"] == benchmark and r["subset"] == "all"]
        if not main:
            continue
        if benchmark == "narrativeqa_test":
            lines += ["## NarrativeQA test", "",
                      "| reader | system | F1 | 95 % CI (questions) | 95 % CI (stories) | EM | ROUGE-L | refused | "
                      "evidence tokens (median) | question hours |", "|---|---|---|---|---|---|---|---|---|---|"]
            for r in main:
                lines.append(f"| {r['reader']} | {r['system']} | {_fmt(r['f1'])} | [{_fmt(r['f1_lo'])}, "
                             f"{_fmt(r['f1_hi'])}] | [{_fmt(r['f1_story_lo'])}, {_fmt(r['f1_story_hi'])}] | "
                             f"{_fmt(r.get('em'))} | {_fmt(r.get('rouge_l'))} | {_fmt(r.get('refused'), 3)} | "
                             f"{_fmt(r.get('evidence_tokens_median'), 0)} | {_fmt(r.get('question_hours'), 1)} |")
        else:
            lines += ["## HotpotQA dev, distractor", "",
                      "| reader | system | F1 | 95 % CI | EM | official F1 | official EM | retrieval F1 | hit@5 | "
                      "MAP@10 | refused | evidence tokens (median) | question hours |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in main:
                lines.append(f"| {r['reader']} | {r['system']} | {_fmt(r['f1'])} | [{_fmt(r['f1_lo'])}, "
                             f"{_fmt(r['f1_hi'])}] | {_fmt(r.get('em'))} | {_fmt(r.get('official_f1'))} | "
                             f"{_fmt(r.get('official_em'))} | {_fmt(r.get('retrieval_f1'))} | {_fmt(r.get('hit5'))} | "
                             f"{_fmt(r.get('map10'))} | {_fmt(r.get('refused'), 3)} | "
                             f"{_fmt(r.get('evidence_tokens_median'), 0)} | {_fmt(r.get('question_hours'), 1)} |")
        subsets = [s for s in dict.fromkeys(r["subset"] for r in rows if r["benchmark"] == benchmark) if s != "all"]
        systems = list(dict.fromkeys((r["reader"], r["system"]) for r in main))
        lines += ["", "F1 by subset:", "",
                  "| subset | n | " + " | ".join(f"{s} ({rd})" for rd, s in systems) + " |",
                  "|---|---|" + "---|" * len(systems)]
        for s in subsets:
            sub = {(r["reader"], r["system"]): r for r in rows if r["benchmark"] == benchmark and r["subset"] == s}
            n = next(iter(sub.values()))["n"]
            lines.append(f"| {s} | {n} | " + " | ".join(_fmt(sub[k]["f1"]) for k in systems) + " |")
        lines.append("")
    (out / "COMPARISON_FULL.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- stats ------------------------------------------------------------------------------------


def families(cells: dict, hotpot_keep=None) -> dict:
    """The full round's families: (title, tests, directional, cluster function per test)."""
    nqa, hq = cells["narrativeqa_test"], cells["hotpotqa_full"]

    def llama(c, system):
        return c[("Llama", system)]

    measures_x = (("narrativeqa_test", "answer", nqa, "f1", story_of),
                  ("hotpotqa_full", "answer", hq, "f1", None),
                  ("hotpotqa_full", "retrieval", hq, "retrieval_f1", None),
                  ("hotpotqa_full", "map10", hq, "map10", None))
    out = {
        "declared": ("The declared comparison carried over (NarrativeQA answer, ours vs M2, directional)",
                     [("narrativeqa_test answer: ours vs M2", scores(llama(nqa, "M2"), "f1"),
                       scores(llama(nqa, "OURS"), "f1"), None)], True, [story_of]),
        "x": ("Ours against M1-M4 (exploratory, Holm m = 16)",
              [(f"{b} {m}: ours vs {c}", scores(llama(cell, c), key), scores(llama(cell, "OURS"), key), None)
               for b, m, cell, key, _ in measures_x for c in SYSTEMS],
              False, [cl for *_, cl in measures_x for _ in SYSTEMS]),
        "plain": ("Ours' evidence under the baselines' prompt: ours' plain answer against M2-M4 (Holm m = 6)",
                  [(f"{b} answer: ours plain vs {c}", scores(llama(cell, c), "f1"),
                    scores(llama(cell, "OURS plain"), "f1"), None)
                   for b, cell, _ in (("narrativeqa_test", nqa, story_of), ("hotpotqa_full", hq, None))
                   for c in ("M2", "M3", "M4")],
                  False, [story_of] * 3 + [None] * 3),
    }
    if hotpot_keep is not None:
        out["untouched"] = ("HotpotQA's untouched 6,105 (Holm m = 12)",
                            [(f"hotpotqa_full {m} (untouched): ours vs {c}",
                              scores(llama(hq, c), key, hotpot_keep), scores(llama(hq, "OURS"), key, hotpot_keep), None)
                             for m, key in (("answer", "f1"), ("retrieval", "retrieval_f1"), ("map10", "map10"))
                             for c in SYSTEMS], False, [None] * 12)
    return out


def narrativeqa_agreement(fams: dict, declared: dict, clustered: dict) -> list[str]:
    """How many NarrativeQA verdicts the registered per-question test and the story-level test
    share, and each one they do not, as the two families computed them."""
    pairs = []
    for k, (_title, tests, _d, cls) in fams.items():
        by_name = {r["name"]: r for r in clustered[k]}
        for row, cl in zip(declared[k], cls):
            if cl is not None:
                pairs.append((row["name"], row["verdict"], by_name[row["name"]]["verdict"]))
    if not pairs:
        return []
    differ = [p for p in pairs if p[1] != p[2]]
    lines = [f"NarrativeQA verdicts the per-question and story-level tests share: "
             f"{len(pairs) - len(differ)} of {len(pairs)}."]
    lines += [f"  differs: {name}: per question {q}, by story {s}" for name, q, s in differ]
    return lines + [""]


def stats(cells: dict, out: Path, hotpot_keep=None) -> list[dict]:
    """Every family per question, then the families with a NarrativeQA test by story; one seeded
    stream for the first pass and one for the second, as report_ours."""
    fams = families(cells, hotpot_keep)
    rng = np.random.default_rng(SEED)
    declared = {k: run_family(tests, rng, directional=d) for k, (_, tests, d, _) in fams.items()}
    cluster_rng = np.random.default_rng(SEED)
    clustered = {k: clustered_family(declared[k], [(*t, cl) for t, cl in zip(tests, cls)], cluster_rng,
                                     directional=d)
                 for k, (_, tests, d, cls) in fams.items()}
    lines = ["The full round's statistics: ours (Llama-3.1-8B-Instruct, e77ef1d48101c109) against M1-M4 "
             "under the same reader, every question paired. Sign-flip permutation and percentile bootstrap, "
             f"{N_PERM:,} each, seed {SEED}; Holm within each family; alpha {ALPHA}. MDE = {MDE_Z} x SE.", ""]
    for k, (title, *_rest) in fams.items():
        lines += [f"=== {title}: per question ===",
                  f"{'comparison':52s} {'n':>6s} {'delta':>8s} {'SD':>7s} {'MDE':>7s} {'95% CI':>19s} "
                  f"{'p':>7s} {'p_holm':>7s}  verdict"]
        for r in declared[k]:
            lines.append(f"{r['name']:52s} {r['n']:6d} {r['delta']:+8.4f} {r['sd']:7.4f} {r['mde']:7.4f} "
                         f"[{r['lo']:+.4f},{r['hi']:+.4f}] {r['p']:7.4f} {r['p_holm']:7.4f}  {r['verdict']}")
        lines.append("")
    lines += ["Below, every NarrativeQA comparison resamples and sign-flips whole stories (355; SE cluster-robust, "
              "deff = (SE / per-question SE)^2); HotpotQA's are the per-question tests (a corpus per question). "
              "The per-question tests above are the registered ones (ADDENDUM 7) and decide (ADDENDUM 9); these "
              "are printed beside them with equal weight. The story-level interval is the sounder one: the "
              "simulation (OURS_VERSIONS \"Full splits\") puts the per-question tests' false positives at 22-53 % "
              "once a story's questions move together, the story-level ones at 5 %, and clustered errors are "
              "the practice for questions sharing a passage (Miller 2024, arXiv:2411.00640).", ""]
    for k, (title, _tests, _d, cls) in fams.items():
        if all(cl is None for cl in cls):
            continue  # no NarrativeQA test in it: the per-question rows above are the family
        lines += [f"=== {title}: NarrativeQA by story, HotpotQA per question ===",
                  f"{'comparison':52s} {'level':>8s} {'n':>6s} {'groups':>6s} {'delta':>8s} {'SE':>7s} "
                  f"{'deff':>6s} {'MDE':>7s} {'95% CI':>19s} {'p':>7s} {'p_holm':>7s}  verdict"]
        for r in clustered[k]:
            lines.append(f"{r['name']:52s} {r['level']:>8s} {r['n']:6d} {r['n_clusters']:6d} {r['delta']:+8.4f} "
                         f"{r['se']:7.4f} {r['deff']:6.2f} {r['mde']:7.4f} [{r['lo']:+.4f},{r['hi']:+.4f}] "
                         f"{r['p']:7.4f} {r['p_holm']:7.4f}  {r['verdict']}")
        lines.append("")
    lines += narrativeqa_agreement(fams, declared, clustered)
    text = "\n".join(lines)
    out.mkdir(parents=True, exist_ok=True)
    (out / "STATS_FULL.txt").write_text(text, encoding="utf-8")
    print(text)
    return [r for k in fams for r in declared[k] + clustered[k]]


# --- CLI ----------------------------------------------------------------------------------------


def load_round(p11: Path, p10: Path, ours: Path):
    """Every cell's per-question measures, per benchmark, and HotpotQA's subsets."""
    cells, subsets = {}, {}
    hotpot = hotpot_subsets()
    for benchmark in SPLITS:
        qs, loader = questions(benchmark)
        cells[benchmark] = load_all(p11, p10, ours, benchmark, qs, loader)
        subsets[benchmark] = subsets_of(benchmark, qs, hotpot)
    return cells, subsets, hotpot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("table", "stats", "both"))
    ap.add_argument("--p11", type=Path, required=True, help=".../outputs/p11_full (the baselines, Llama)")
    ap.add_argument("--p10", type=Path, required=True, help=".../outputs/p10_full (the baselines, Qwen)")
    ap.add_argument("--ours", type=Path, required=True, help=".../outputs/ours_v20_full")
    ap.add_argument("--out", type=Path, default=None, help="Where the report goes (default: the ours bank).")
    args = ap.parse_args()
    out = args.out or args.ours
    cells, subsets, hotpot = load_round(args.p11, args.p10, args.ours)
    if args.command in ("table", "both"):
        rows = [r for b in SPLITS for r in table_rows(b, cells[b], subsets[b])]
        write_table(rows, out)
        print(f"[report] COMPARISON_FULL.csv and .md -> {out}")
    if args.command in ("stats", "both"):
        reg, tun = hotpot["registered"], hotpot["tuning"]
        stats(cells, out, hotpot_keep=lambda q: q not in reg and q not in tun)


if __name__ == "__main__":
    main()
