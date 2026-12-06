"""The ablation's report (scripts/report_ablation.py), end to end on small banks: every arm against
the model on the same questions, the fairness arm against M4 and the model (NarrativeQA by story),
the arms derived from the model's own rows, how much of each arm's input is its comparator's, and
the refusals of a cell that is not what it says."""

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

from scripts import report_ablation as ra
from scripts import report_full as rf
from src.eval.hotpotqa import HotpotQAFullBenchmark
from src.eval.narrativeqa import NarrativeQATestBenchmark
from tests.test_report_full import hq_questions, nqa_questions, row, write_bank

REFUSAL = "No answer available."


def ours_row(benchmark, qid, answer, value, *, arm=None, packed=("a", "b"), first=None, reasked=False,
             reader=None, calls=5, system="OURS"):
    r = row(system, benchmark, qid, answer, value, em=value)
    r["metadata"].update({"packed_ids": list(packed), "ours_n_llm_calls": calls,
                          "ours_first_answer": first if first is not None else answer,
                          "ours_reasked": reasked, "ours_reader_answer": reader if reader is not None else answer,
                          "ours_code": f"code-{arm or 'model'}"})
    if arm:
        r["metadata"]["ours_ablation"] = arm
    return r


def make_banks(root: Path):
    """The model right everywhere; M4 right on every other question; no_tree right on two in three
    (other evidence); no_cut gives the reader's longer answer (the same evidence and first answer);
    the fairness arm reads M4's evidence and is right on every other question but one."""
    nqa, hq = nqa_questions(), hq_questions()
    for benchmark, qs in (("hotpotqa_full", hq), ("narrativeqa_test", nqa)):
        gold = {qid: q.gold_answers[0].free_form for qid, q in qs.items()}
        model = [ours_row(benchmark, qid, gold[qid], 1.0, reasked=k == 1,
                          reader=f"{gold[qid]} it is" if k % 2 else gold[qid])
                 for k, qid in enumerate(qs)]
        write_bank(root / "ours_v20_full", benchmark, "OURS", model)
        m4 = []
        for k, qid in enumerate(qs):
            m4_row = row("M4", benchmark, qid, gold[qid] if k % 2 == 0 else REFUSAL, float(k % 2 == 0))
            m4_row["metadata"]["packed_ids"] = [f"m4-{k}"]
            m4.append(m4_row)
        write_bank(root / "p11_full", benchmark, "M4", m4)
        fair = [ours_row(benchmark, qid, gold[qid] if k % 2 == 0 or k == 1 else "wrong", float(k % 2 == 0 or k == 1),
                         arm="m4_evidence", packed=(f"m4-{k}",), calls=2)
                for k, qid in enumerate(qs)]
        write_bank(root / "ours_v20_ablation" / "m4_evidence", benchmark, "OURS", fair)
    hq_gold = {qid: q.gold_answers[0].free_form for qid, q in hq.items()}
    write_bank(root / "ours_v20_ablation" / "no_tree", "hotpotqa_full", "OURS",
               [ours_row("hotpotqa_full", qid, hq_gold[qid] if k % 3 else "wrong", float(k % 3 != 0),
                         arm="no_tree", packed=("c",)) for k, qid in enumerate(hq)])
    write_bank(root / "ours_v20_ablation" / "no_cut", "hotpotqa_full", "OURS",
               [ours_row("hotpotqa_full", qid, f"{hq_gold[qid]} it is" if k % 2 else hq_gold[qid], 1.0 if k % 2 == 0 else 0.8,
                         arm="no_cut", first=hq_gold[qid]) for k, qid in enumerate(hq)])
    return nqa, hq


class TestTheAblationReport(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.nqa, self.hq = make_banks(self.root)
        loaders = {"narrativeqa_test": (self.nqa, NarrativeQATestBenchmark()),
                   "hotpotqa_full": (self.hq, HotpotQAFullBenchmark())}
        for patch in (mock.patch.object(rf, "questions", lambda b: loaders[b]),
                      mock.patch.object(rf, "rouge_l", lambda p, refs: float(p in refs))):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.td.cleanup)

    def _main(self, command):
        argv = ["report_ablation", command, "--ablation", str(self.root / "ours_v20_ablation"),
                "--ours", str(self.root / "ours_v20_full"), "--p11", str(self.root / "p11_full"),
                "--out", str(self.root / "out")]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()) as out:
            ra.main()
        return out.getvalue()

    def _table(self):
        self._main("table")
        with (self.root / "out" / "ABLATION.csv").open(encoding="utf-8") as f:
            return {(r["benchmark"], r["system"]): r for r in csv.DictReader(f)}

    def test_the_arms_run_and_only_those(self):
        got = self._table()
        self.assertEqual(sorted(s for b, s in got if b == "hotpotqa_full"),
                         sorted(["model", "M4", "no_tree", "no_cut", "m4_evidence", *ra.DERIVED]))
        # NarrativeQA holds the fairness arm alone, beside the model, M4 and the derived arms.
        self.assertEqual(sorted(s for b, s in got if b == "narrativeqa_test"),
                         sorted(["model", "M4", "m4_evidence", *ra.DERIVED]))

    def test_the_measures_and_the_change_against_the_model(self):
        got = self._table()
        no_tree = got[("hotpotqa_full", "no_tree")]
        self.assertAlmostEqual(float(no_tree["f1"]), 4 / 6)
        self.assertAlmostEqual(float(no_tree["delta_vs_model"]), 4 / 6 - 1.0)
        self.assertAlmostEqual(float(got[("hotpotqa_full", "m4_evidence")]["llm_calls"]), 2.0)
        self.assertNotEqual(got[("narrativeqa_test", "m4_evidence")]["f1_story_lo"], "")

    def test_how_much_of_each_arms_input_is_its_comparators(self):
        got = self._table()
        self.assertEqual(float(got[("hotpotqa_full", "no_cut")]["same_evidence"]), 1.0)
        self.assertEqual(float(got[("hotpotqa_full", "no_cut")]["same_first_answer"]), 1.0)
        self.assertEqual(float(got[("hotpotqa_full", "no_tree")]["same_evidence"]), 0.0)
        self.assertEqual(got[("hotpotqa_full", "no_tree")]["same_first_answer"], "")
        # The fairness arm's evidence is M4's, question for question.
        self.assertEqual(float(got[("hotpotqa_full", "m4_evidence")]["same_evidence"]), 1.0)

    def test_the_derived_arms(self):
        got = self._table()
        # No re-asking: the one re-asked question left at its refusal, rescored as the refusal
        # (which shares a word with these golds).
        no_reask = got[("hotpotqa_full", "no_reask (derived)")]
        refusal = HotpotQAFullBenchmark().score_answer(REFUSAL, self.hq["h1"]).value
        self.assertAlmostEqual(float(no_reask["f1"]), (5 + refusal) / 6)
        self.assertAlmostEqual(float(no_reask["refused"]), 1 / 6)
        # No cut: the reader's own answer, rescored from its text.
        self.assertLess(float(got[("hotpotqa_full", "no_cut (derived)")]["f1"]), 1.0)

    def test_the_stats(self):
        printed = self._main("stats")
        text = (self.root / "out" / "STATS_ABLATION.txt").read_text(encoding="utf-8")
        self.assertEqual(text.strip(), printed.strip())
        self.assertIn("the model against each removal (Holm m = 2 of 10", text)
        self.assertIn("the fairness arm, ours' answer step on M4's evidence (Holm m = 4 of 4)", text)
        self.assertIn("the model against each retrieval arm (Holm m = 2 of 14)", text)
        self.assertIn("hotpotqa_full answer: model vs no_tree", text)
        story = [line for line in text.splitlines() if "narrativeqa_test" in line and " story " in line]
        self.assertEqual(len(story), 2)
        self.assertTrue(all("     3 " in line for line in story))

    def test_rows_of_another_arm_or_two_codes_are_refused(self):
        path = self.root / "ours_v20_ablation" / "no_tree" / "hotpotqa_full_OURS_validation.jsonl"
        good = path.read_text(encoding="utf-8")
        path.write_text(good.replace('"ours_ablation": "no_tree"', '"ours_ablation": "no_cut"', 1), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "not of no_tree"):
            self._main("table")
        path.write_text(good.replace('"code-no_tree"', '"code-other"', 1), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "2 codes"):
            self._main("table")

    def test_an_arm_missing_a_question_is_refused(self):
        path = self.root / "ours_v20_ablation" / "no_cut" / "hotpotqa_full_OURS_validation.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "does not hold each question once"):
            self._main("table")

    def test_the_arms_are_the_configs(self):
        from ours import config as settings
        self.assertEqual(sorted(ra.ARMS), sorted(settings.ABLATIONS))
        self.assertEqual(len(ra.REMOVALS), 10)
        self.assertEqual(len(ra.RETRIEVAL_ARMS), 7)


if __name__ == "__main__":
    unittest.main()
