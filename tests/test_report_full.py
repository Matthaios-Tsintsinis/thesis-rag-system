"""The full round's report (scripts/report_full.py): ours against M1-M4 on NarrativeQA's test split
and HotpotQA's dev set, read-only on the banks. The official HotpotQA evaluator transcribed, ROUGE-L
at AllenNLP's NarrativeQA configuration, the grid's tests run in passes with the same draws (so the
same numbers), NarrativeQA tested by story, HotpotQA's subsets, and the table and stats end to end
on small banks."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts import report_full as rf
from scripts import report_ours as ro
from src.eval.hotpotqa import HotpotQAFullBenchmark, hotpot_token_f1
from src.eval.narrativeqa import NarrativeQATestBenchmark
from src.eval.types import ANSWER_TYPE_FREE_FORM, EvalQuery, GoldAnswer

try:
    import rouge  # noqa: F401
    HAVE_ROUGE = True
except ImportError:
    HAVE_ROUGE = False


class TestOfficialHotpotEvaluator(unittest.TestCase):
    def test_normalisation_articles_punctuation_case(self):
        self.assertEqual(rf.official_normalize("The  Beatles!"), "beatles")
        self.assertEqual(rf.official_em("the Beatles", "Beatles."), 1.0)

    def test_the_yes_no_guard(self):
        self.assertEqual(rf.official_f1("yes it is", "yes"), 0.0)
        self.assertEqual(rf.official_f1("no", "yes"), 0.0)
        self.assertEqual(rf.official_f1("yes", "yes"), 1.0)

    def test_answers_the_normalisation_erases(self):
        # 'The The' and '!!!' (two dev golds): F1 0 for every prediction, EM 1 only for one that
        # also normalises to nothing.
        self.assertEqual(rf.official_f1("The The", "The The"), 0.0)
        self.assertEqual(rf.official_em("!!!", "!!!"), 1.0)
        self.assertEqual(rf.official_em("Paris", "!!!"), 0.0)

    def test_equal_to_the_harness_scorer_on_ascii(self):
        pairs = [("Barack Obama", "Obama"), ("1998 film", "1998"), ("New York City", "the city of New York"),
                 ("no answer available", "Lisbon"), ("Yes", "yes"), ("a b c", "c b a d")]
        for p, g in pairs:
            self.assertAlmostEqual(rf.official_f1(p, g), hotpot_token_f1(p, g), places=12)


class TestRougeL(unittest.TestCase):
    def test_the_configuration_is_allennlps(self):
        self.assertEqual(rf.ALLENNLP_ROUGE_L_CONFIG, {
            "metrics": ["rouge-l"], "max_n": 4, "limit_length": True, "length_limit": 100,
            "length_limit_type": "words", "apply_avg": True, "apply_best": True, "alpha": 0.5,
            "weight_factor": 1.2, "stemming": True})

    @unittest.skipUnless(HAVE_ROUGE, "py-rouge is not installed on this host")
    def test_max_over_references_and_the_empty_answer(self):
        self.assertAlmostEqual(rf.rouge_l("he walks with a limp", ["a game leg", "he walks with a limp"]), 1.0)
        self.assertEqual(rf.rouge_l("   ", ["anything"]), 0.0)
        self.assertLess(rf.rouge_l("a game", ["a game leg"]), 1.0)


class TestSameDrawsInPasses(unittest.TestCase):
    """The memory-light tests give report_ours' numbers: numpy fills a (k, n) draw row by row."""

    def test_permutation_and_bootstrap_equal_the_grids(self):
        d = np.random.default_rng(3).normal(0.05, 0.4, size=57)
        for chunk in (300, 333, 10_000):
            self.assertEqual(rf.permutation_p(d, np.random.default_rng(7), chunk=chunk),
                             ro.permutation_p(d, np.random.default_rng(7)))
            self.assertEqual(rf.bootstrap_ci(d, np.random.default_rng(7), chunk=chunk),
                             ro.bootstrap_ci(d, np.random.default_rng(7)))

    def test_a_family_equals_the_grids(self):
        g = np.random.default_rng(11)
        tests = []
        for i in range(3):
            a = {f"q{j}": float(v) for j, v in enumerate(g.random(40))}
            b = {f"q{j}": float(v) for j, v in enumerate(g.random(40) + 0.1 * i)}
            tests.append((f"t{i}", a, b, None))
        mine = rf.run_family(tests, np.random.default_rng(ro.SEED), directional=False)
        grid = ro.run_family(tests, np.random.default_rng(ro.SEED), directional=False)
        self.assertEqual(mine, grid)


# --- small banks ------------------------------------------------------------------------------

NQA_STORIES = {"s0": ("gutenberg", 4), "s1": ("movie", 3), "s2": ("movie", 5)}
HQ_IDS = ["h0", "h1", "h2", "h3", "h4", "5a774c0155429966f1a36ce2"]


def nqa_questions():
    qs = {}
    for story, (kind, n) in NQA_STORIES.items():
        for i in range(n):
            qid = f"{story}::q{i}"
            qs[qid] = EvalQuery(query_id=qid, question_text="who?", parent_scope=story,
                                gold_answers=(GoldAnswer(ANSWER_TYPE_FREE_FORM, free_form=f"gold {story} {i}"),
                                              GoldAnswer(ANSWER_TYPE_FREE_FORM, free_form="second ref")),
                                gold_passage_sets=(), question_type=kind)
    return qs


def hq_questions():
    return {qid: EvalQuery(query_id=qid, question_text="what?", parent_scope=None,
                           gold_answers=(GoldAnswer(ANSWER_TYPE_FREE_FORM, free_form=f"answer {k}"),),
                           gold_passage_sets=(frozenset({("T", "0")}),),
                           question_type="bridge" if k % 2 else "comparison")
            for k, qid in enumerate(HQ_IDS)}


def row(system, benchmark, qid, answer, value, *, plain=None, retrieval_f1=0.2, em=0.0):
    r = {"system_id": system, "benchmark": benchmark, "query_id": qid, "predicted_answer": answer,
         "answer": {"value": value, "metadata": {"abstained": answer == "No answer available.",
                                                 "exact_match": em}},
         "evidence_tokens": 100, "latency_s": 3.6,
         "retrieval": ({"skipped": True} if benchmark == "narrativeqa_test" else
                       {"skipped": False, "f1": retrieval_f1, "hit_at_k": {"5": 1.0}, "map_at_k": {"10": 0.5}}),
         "metadata": {}}
    if plain is not None:
        r["metadata"]["ours_plain_answer"] = plain
    return r


def write_bank(path: Path, benchmark: str, system: str, rows):
    path.mkdir(parents=True, exist_ok=True)
    split = rf.SPLITS[benchmark]
    (path / f"{benchmark}_{system}_{split}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def make_round(root: Path):
    """Three banks over 12 NarrativeQA questions (3 stories) and 6 HotpotQA ones. Ours answers
    every question right; M1 none; M2-M4 half; Qwen's baselines a quarter."""
    nqa, hq = nqa_questions(), hq_questions()
    for bank in ("p11_full", "p10_full"):
        for system in rf.SYSTEMS:
            for benchmark, qs in (("narrativeqa_test", nqa), ("hotpotqa_full", hq)):
                rows = []
                for k, (qid, q) in enumerate(qs.items()):
                    right = system != "M1" and k % (2 if bank == "p11_full" else 4) == 0
                    gold = q.gold_answers[0].free_form
                    rows.append(row(system, benchmark, qid, gold if right else "No answer available.",
                                    1.0 if right else 0.0, em=1.0 if right else 0.0))
                write_bank(root / bank, benchmark, system, rows)
    for benchmark, qs in (("narrativeqa_test", nqa), ("hotpotqa_full", hq)):
        write_bank(root / "ours_v20_full", benchmark, "OURS",
                   [row("OURS", benchmark, qid, q.gold_answers[0].free_form, 1.0, em=1.0,
                        plain=q.gold_answers[0].free_form if k % 3 == 0 else "something else")
                    for k, (qid, q) in enumerate(qs.items())])
    return nqa, hq


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.nqa, self.hq = make_round(self.root)
        loaders = {"narrativeqa_test": (self.nqa, NarrativeQATestBenchmark()),
                   "hotpotqa_full": (self.hq, HotpotQAFullBenchmark())}
        for patch in (mock.patch.object(rf, "questions", lambda b: loaders[b]),
                      mock.patch.object(rf, "hotpot_subsets", lambda: {"registered": {"h0", "h1"},
                                                                       "tuning": {"h2"}}),
                      mock.patch.object(rf, "rouge_l", lambda p, refs: float(p in refs))):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.td.cleanup)

    def _main(self, command):
        argv = ["report_full", command, "--p11", str(self.root / "p11_full"), "--p10", str(self.root / "p10_full"),
                "--ours", str(self.root / "ours_v20_full"), "--out", str(self.root / "out")]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()) as out:
            rf.main()
        return out.getvalue()

    def test_the_table(self):
        self._main("table")
        with (self.root / "out" / "COMPARISON_FULL.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        got = {(r["benchmark"], r["subset"], r["reader"], r["system"]): r for r in rows}
        # Every system under Llama, ours and its plain answer; the Qwen column without ours.
        self.assertIn(("narrativeqa_test", "all", "Llama", "OURS plain"), got)
        self.assertNotIn(("narrativeqa_test", "all", "Qwen", "OURS"), got)
        ours = got[("narrativeqa_test", "all", "Llama", "OURS")]
        self.assertEqual((ours["n"], float(ours["f1"]), float(ours["em"]), float(ours["rouge_l"])),
                         ("12", 1.0, 1.0, 1.0))
        # Ours' plain answer rescored from its own text: right on every third question.
        self.assertAlmostEqual(float(got[("narrativeqa_test", "all", "Llama", "OURS plain")]["f1"]), 4 / 12)
        self.assertAlmostEqual(float(got[("hotpotqa_full", "all", "Llama", "M2")]["f1"]), 3 / 6)
        self.assertAlmostEqual(float(got[("hotpotqa_full", "all", "Llama", "M2")]["refused"]), 3 / 6)
        self.assertAlmostEqual(float(got[("hotpotqa_full", "all", "Llama", "OURS")]["official_f1"]), 1.0)
        # NarrativeQA's story interval beside the question one.
        self.assertNotEqual(ours["f1_story_lo"], "")
        # HotpotQA's subsets.
        self.assertEqual(got[("hotpotqa_full", "untouched", "Llama", "OURS")]["n"], "3")
        self.assertEqual(got[("hotpotqa_full", "registered", "Llama", "OURS")]["n"], "2")
        self.assertEqual(got[("hotpotqa_full", "tuning (draw a)", "Llama", "OURS")]["n"], "1")
        self.assertEqual(got[("hotpotqa_full", "without the 3 empty corpora", "Llama", "OURS")]["n"], "5")
        self.assertEqual(got[("narrativeqa_test", "movie", "Llama", "OURS")]["n"], "8")
        md = (self.root / "out" / "COMPARISON_FULL.md").read_text(encoding="utf-8")
        self.assertIn("## NarrativeQA test", md)
        self.assertIn("## HotpotQA dev, distractor", md)

    def test_the_stats(self):
        printed = self._main("stats")
        text = (self.root / "out" / "STATS_FULL.txt").read_text(encoding="utf-8")
        self.assertEqual(text.strip(), printed.strip())
        for title in ("The declared comparison carried over", "Ours against M1-M4 (exploratory, Holm m = 16)",
                      "ours' plain answer against M2-M4 (Holm m = 6)", "HotpotQA's untouched 6,105 (Holm m = 12)"):
            self.assertIn(title, text)
        self.assertIn("NarrativeQA by story", text)
        # The story-level rows say so and count the stories.
        story_rows = [line for line in text.splitlines()
                      if " story " in line and "narrativeqa_test" in line and not line.startswith("  differs")]
        self.assertTrue(story_rows)
        self.assertTrue(all("     3 " in line for line in story_rows))
        # ADDENDUM 9: the registered per-question test decides; the story level is printed beside it,
        # with the count of NarrativeQA verdicts the two share (one declared, four exploratory, three plain).
        self.assertIn("The per-question tests above are the registered ones (ADDENDUM 7) and decide (ADDENDUM 9)",
                      text)
        self.assertNotIn("read NarrativeQA here", text)
        agree = [line for line in text.splitlines() if line.startswith("NarrativeQA verdicts")]
        self.assertEqual(len(agree), 1)
        self.assertTrue(agree[0].endswith(" of 8."), agree[0])

    def test_the_agreement_names_each_verdict_the_tests_do_not_share(self):
        from scripts.report_full import narrativeqa_agreement
        fams = {"f": ("t", [None, None, None], False, [None, object(), object()])}
        declared = {"f": [{"name": "h", "verdict": "SUPPORTED"}, {"name": "a", "verdict": "SUPPORTED"},
                          {"name": "b", "verdict": "NOT SUPPORTED"}]}
        clustered = {"f": [{"name": "h", "verdict": "SUPPORTED"}, {"name": "a", "verdict": "NOT SUPPORTED"},
                           {"name": "b", "verdict": "NOT SUPPORTED"}]}
        lines = narrativeqa_agreement(fams, declared, clustered)
        self.assertEqual(lines[0], "NarrativeQA verdicts the per-question and story-level tests share: 1 of 2.")
        self.assertEqual(lines[1], "  differs: a: per question SUPPORTED, by story NOT SUPPORTED")
        self.assertEqual(narrativeqa_agreement({"f": ("t", [None], False, [None])},
                                               {"f": [{"name": "h", "verdict": "SUPPORTED"}]},
                                               {"f": [{"name": "h", "verdict": "SUPPORTED"}]}), [])

    def test_a_bank_missing_a_question_is_refused(self):
        path = self.root / "p11_full" / "hotpotqa_full_M3_validation.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "does not hold each question once"):
            self._main("table")

    def test_rows_of_another_cell_are_refused(self):
        path = self.root / "p10_full" / "narrativeqa_test_M2_test.jsonl"
        path.write_text(path.read_text(encoding="utf-8").replace('"system_id": "M2"', '"system_id": "M3"'),
                        encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "rows of another cell"):
            self._main("table")


class TestFamilies(unittest.TestCase):
    def test_sizes_and_the_story_level(self):
        nqa = {k: {q: {"f1": 0.0, "retrieval_f1": 0.0, "map10": 0.0} for q in ("s0::q0", "s1::q0")}
               for k in [("Llama", s) for s in (*rf.SYSTEMS, "OURS", "OURS plain")]}
        hq = {k: {q: {"f1": 0.0, "retrieval_f1": 0.0, "map10": 0.0} for q in ("h0", "h1")} for k in nqa}
        fams = rf.families({"narrativeqa_test": nqa, "hotpotqa_full": hq}, hotpot_keep=lambda q: q == "h0")
        sizes = {k: len(v[1]) for k, v in fams.items()}
        self.assertEqual(sizes, {"declared": 1, "x": 16, "plain": 6, "untouched": 12})
        # NarrativeQA's comparisons by story, HotpotQA's per question.
        for _, tests, _, clusters in fams.values():
            for (name, *_), cluster in zip(tests, clusters):
                self.assertIs(cluster, ro.story_of if name.startswith("narrativeqa_test") else None)
        self.assertTrue(fams["declared"][2])
        self.assertFalse(fams["x"][2])


if __name__ == "__main__":
    unittest.main()
