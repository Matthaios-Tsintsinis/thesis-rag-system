"""Pins the ablation (v20.4, the operator 2026-12-07): each arm is the full round's model with
one part taken out, named by THESIS_OURS_ABLATION in the runner's environment; unset, every
switch is on and the model is the full round's. The fairness arm (m4_evidence) hands M4's own
evidence, from M4's own trees, to ours' answer step. Every arm reads only trees that exist and
carries its own code; the cell runs the runner's own command into the ablation's bank."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from ours import config as settings
from ours import model as om
from scripts import dev_ours
from src.eval.types import CorpusItem
from src.retrievers.m4_raptor import RaptorSystem
from tests.test_ours_pipeline import VIEW, _index, _no_bm25
from tests.test_ours_reasoning import ReasoningReader
from tests.test_ours_smoke import (ANSWERS, DECOMPOSITIONS, FakeReader, Q0, Q1, hotpot_unit,
                                   llama_config, ours_fakes)

ARMS = ["m4_embedder", "m4_evidence", "no_bm25", "no_cut", "no_decomposition", "no_reask",
        "no_reasoning", "no_reranker", "no_sections", "no_tree", "no_views"]
ROOT = Path(__file__).resolve().parents[1]


def run_arm(arm, reader, question=Q0, unit=None, encoder=None):
    """The full round's tree for a unit, then one question under an arm (None: the model);
    encoder, if given, stands in for the reranker while the arm runs."""
    unit = unit or hotpot_unit(0)
    with tempfile.TemporaryDirectory() as td, ours_fakes(td, reader):
        om.OursSystem(config=llama_config()).index_items(unit.corpus)
        reader.prompts.clear()
        patches = om.ablation_settings(arm) if arm else {}
        with mock.patch.multiple(settings, **patches) if patches else contextlib.nullcontext(), \
                mock.patch("ours.model.cross_encoder_scores", encoder) if encoder else contextlib.nullcontext():
            system = om.OursSystem(config=llama_config())
            system.index_items(unit.corpus)
            return system.answer(question)


def asked(reader, prompt):
    return [u for s, u in reader.prompts if s == prompt]


class TestTheArms(unittest.TestCase):
    def test_eleven_arms_each_one_change(self):
        self.assertEqual(sorted(settings.ABLATIONS), ARMS)
        for arm, overrides in settings.ABLATIONS.items():
            for name in overrides:
                self.assertTrue(hasattr(settings, name), (arm, name))
        # The removals each turn one part off; the embedder arm puts M4's in bge-m3's place;
        # the reranker's confidence goes with the reranker.
        self.assertEqual(settings.ABLATIONS["m4_embedder"], {"SECOND_EMBEDDER_MODE": "off"})
        self.assertEqual(settings.ABLATIONS["no_reranker"],
                         {"RERANK": False, "PASS_RETRIEVAL_CONFIDENCE_TO_LLM": False})

    def test_unset_every_switch_is_on(self):
        self.assertEqual(settings.ABLATION, "")
        for name in ("DECOMPOSE", "VIEWS", "RERANK", "TREE", "SECTIONS", "BM25", "REASON_FIRST",
                     "REASK_REFUSALS", "SHORT_ANSWER", "PASS_RETRIEVAL_CONFIDENCE_TO_LLM", "PLAIN_ANSWER"):
            self.assertIs(getattr(settings, name), True, name)
        self.assertIs(settings.M4_EVIDENCE, False)
        self.assertEqual(settings.SECOND_EMBEDDER_MODE, "only")

    def test_an_arm_runs_without_the_plain_answer_and_names_itself(self):
        overrides = om.ablation_settings("no_tree")
        self.assertEqual(overrides, {"ABLATION": "no_tree", "PLAIN_ANSWER": False, "TREE": False})

    def test_an_unknown_arm_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "unknown ablation 'no_such'"):
            om.ablation_settings("no_such")

    def test_each_arm_its_own_code_and_the_model_its_own(self):
        codes = {arm: om.code_fingerprint(arm) for arm in ARMS}
        self.assertEqual(len(set(codes.values())), len(ARMS))
        self.assertNotIn(om.CODE_FINGERPRINT, codes.values())
        self.assertEqual(om.code_fingerprint(), om.CODE_FINGERPRINT)
        self.assertEqual(om.BASE_FINGERPRINT, om.CODE_FINGERPRINT)

    def test_the_environment_names_the_arm_at_import(self):
        code = ("from ours import config as s, model as m; "
                "print(s.ABLATION, s.TREE, s.PLAIN_ANSWER, m.CODE_FINGERPRINT == m.code_fingerprint('no_tree'), "
                "m.BASE_FINGERPRINT == m.code_fingerprint())")
        env = dict(os.environ, THESIS_OURS_ABLATION="no_tree")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True,
                             text=True, check=True).stdout.split()
        self.assertEqual(out, ["no_tree", "False", "False", "True", "True"])
        env["THESIS_OURS_ABLATION"] = "no_such"
        failed = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("unknown ablation", failed.stderr + failed.stdout)


class TestRetrievalArms(unittest.TestCase):
    """Each retrieval arm on the hand-built tree or a whole question."""

    def test_no_tree_searches_leaves_only(self):
        index = _index()
        ranking = [[(i, 1.0 - i / 100) for i in range(12)]]
        with mock.patch.multiple(settings, MAX_CHUNKS_PER_RAPTOR_CLUSTER=1):
            capped = om.aspect_pool(index, ranking)
            with mock.patch.multiple(settings, TREE=False):
                hits = om.collapsed_candidates(index, VIEW, _no_bm25(index))
                self.assertEqual(om.multi_branch_candidates(index, VIEW, _no_bm25(index)), [])
                pool = om.aspect_pool(index, ranking)
                orient = om.orientation(index, [[0, 6]], 10_000)
        by_cosine = sorted(range(12), key=lambda i: -[0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.95, 0.15, 0.6, 0.05, 0.5, 0.4][i])
        self.assertEqual([leaf for leaf, _ in hits], by_cosine)
        self.assertEqual(len(capped), 4)  # one leaf per RAPTOR cluster with the tree ...
        self.assertEqual(len(pool), 12)  # ... and no clusters without it
        self.assertEqual([kind for kind, *_ in orient[0]], ["title", "title"])  # titles, no summaries

    def test_no_sections_keeps_the_fused_order_and_no_titles(self):
        index = _index()
        scored = [(i, 1.0 - i / 100) for i in (0, 1, 2, 3, 4)]
        with mock.patch.multiple(settings, SECTIONS=False):
            out = om.apply_structure(index, scored, "Alpha Lake")
            orient = om.orientation(index, [[0, 6]], 10_000)
        self.assertEqual(out, scored)  # no cap of 3, no title bias, no neighbours
        self.assertTrue(orient[0])
        self.assertTrue(all(kind == "summary" for kind, *_ in orient[0]))

    def test_no_bm25_scores_nothing_and_the_dense_leg_alone_ranks(self):
        index = _index()
        with mock.patch.multiple(settings, BM25=False):
            scores = om.bm25_scores(index, "leaf 0 text")
            hits = om.collapsed_candidates(index, VIEW, scores)
        self.assertEqual(scores.tolist(), [0.0] * 12)
        self.assertEqual(hits, om.collapsed_candidates(index, VIEW, _no_bm25(index)))

    def test_m4_embedder_searches_with_mpnet(self):
        seen = []
        with mock.patch.multiple(settings, SECOND_EMBEDDER_MODE="off"), \
                mock.patch("src.models.embed_texts", lambda texts, model_name=None: seen.append(model_name) or np.zeros((len(texts), 3))):
            om.embed_query(["a question"])
        self.assertEqual(seen, [settings.EMBEDDER])

    def test_no_decomposition_one_aspect_the_question_itself(self):
        reader = FakeReader(DECOMPOSITIONS, ANSWERS)
        result = run_arm("no_decomposition", reader)
        self.assertEqual(asked(reader, settings.DECOMPOSE_PROMPT), [])
        self.assertEqual([a["name"] for a in result.extra["ours_aspects"]], ["main"])
        self.assertEqual(asked(reader, settings.PARAPHRASE_PROMPT), [f"Query: {Q0}"])
        self.assertEqual(result.extra["ours_ablation"], "no_decomposition")

    def test_no_views_each_aspect_searches_its_own_words(self):
        reader = FakeReader(DECOMPOSITIONS, ANSWERS)
        result = run_arm("no_views", reader)
        self.assertEqual(asked(reader, settings.PARAPHRASE_PROMPT), [])
        self.assertEqual(asked(reader, settings.HYDE_PROMPT), [])
        self.assertEqual(len(result.extra["ours_aspects"]), 2)
        self.assertEqual(result.n_retrieval_calls, 2 + 1)  # one search per aspect, then the question
        self.assertTrue(result.retrieved)

    def test_no_reranker_never_loads_it_and_shows_no_confidence(self):
        reader = FakeReader(DECOMPOSITIONS, ANSWERS)
        result = run_arm("no_reranker", reader, encoder=mock.Mock(side_effect=AssertionError("reranked")))
        prompt = asked(reader, settings.READER_PROMPT)[0]
        self.assertNotIn("retrieval_confidence", prompt)
        self.assertIn("[Aspect: ", prompt)
        self.assertTrue(result.retrieved)
        self.assertEqual(len(result.retrieved), len(run_arm(None, FakeReader(DECOMPOSITIONS, ANSWERS)).retrieved))


class TestAnswerArms(unittest.TestCase):
    def test_no_reask_leaves_a_refusal(self):
        reader = FakeReader(DECOMPOSITIONS, ANSWERS, reasks={Q1: "the castle"})
        result = run_arm("no_reask", reader, Q1, hotpot_unit(1))
        self.assertEqual(result.answer, settings.REFUSAL)
        self.assertFalse(result.extra["ours_reasked"])
        self.assertEqual(asked(reader, settings.READER_REASK_PROMPT), [])

    def test_no_cut_leaves_the_readers_answer(self):
        reader = FakeReader(DECOMPOSITIONS, {Q0: "They went to the river."}, cuts={"They went to the river.": "the river"})
        result = run_arm("no_cut", reader)
        self.assertEqual(result.answer, "They went to the river.")
        self.assertEqual(asked(reader, settings.SHORT_ANSWER_PROMPT), [])

    def test_no_reasoning_asks_the_baselines_prompt_and_its_second_asking(self):
        reader = ReasoningReader(plain=settings.REFUSAL)
        reader.by_prompt[settings.REASK_PROMPT] = "the castle on the hill"
        result = run_arm("no_reasoning", reader)
        self.assertEqual(asked(reader, settings.READER_PROMPT), [])
        self.assertEqual(asked(reader, settings.READER_REASK_PROMPT), [])
        self.assertEqual(len(asked(reader, settings.ANSWER_PROMPT)), 1)  # the answer, no plain answer beside it
        self.assertEqual(len(asked(reader, settings.REASK_PROMPT)), 1)
        self.assertTrue(result.extra["ours_reasked"])
        self.assertEqual(result.extra["ours_reader_answer"], "the castle on the hill")
        self.assertNotIn("ours_plain_answer", result.extra)

    def test_an_arm_carries_its_code_the_model_carries_its_own(self):
        arm = run_arm("no_cut", FakeReader(DECOMPOSITIONS, ANSWERS))
        model = run_arm(None, FakeReader(DECOMPOSITIONS, ANSWERS))
        self.assertEqual(arm.extra["ours_code"], om.code_fingerprint("no_cut"))
        self.assertEqual(model.extra["ours_code"], om.CODE_FINGERPRINT)
        self.assertNotIn("ours_ablation", model.extra)

    def test_an_arm_reads_only_a_tree_the_full_round_built(self):
        reader = FakeReader(DECOMPOSITIONS, ANSWERS)
        with tempfile.TemporaryDirectory() as td, ours_fakes(td, reader), \
                mock.patch.multiple(settings, **om.ablation_settings("no_tree")):
            with self.assertRaisesRegex(SystemExit, "no tree of the full round"):
                om.OursSystem(config=llama_config()).index_items(hotpot_unit(0).corpus)
            self.assertFalse(any(Path(td).rglob("manifest.json")))


def short_unit():
    """A HotpotQA-shaped unit whose every document is under M4's 200-character filter."""
    items = [CorpusItem(item_id=f"T{j}::sent0", parent_id=f"T{j}", span_id="sent0",
                        text=f"T{j} is a small place.", metadata={"title": f"T{j}", "sent_id": 0})
             for j in range(3)]
    return SimpleNamespace(corpus=tuple(items))


class TestTheFairnessArm(unittest.TestCase):
    """M4's evidence, from M4's own tree, read by ours' answer step."""

    def _m4_then_arm(self, reader, unit, build_m4=True, question=Q0):
        with tempfile.TemporaryDirectory() as td, ours_fakes(td, reader):
            m4 = RaptorSystem(llama_config())
            if build_m4:
                m4.index_items(unit.corpus)
            reader.prompts.clear()
            with mock.patch.multiple(settings, **om.ablation_settings("m4_evidence")), \
                    mock.patch("ours.model.cross_encoder_scores", side_effect=AssertionError("reranked")):
                system = om.OursSystem(config=llama_config())
                system.index_items(unit.corpus)
                result = system.answer(question)
            m4_prepared = m4.prepare(question) if build_m4 else None
            return result, m4_prepared, Path(td)

    def test_m4s_evidence_and_prompt_under_ours_answer_step(self):
        reader = FakeReader(DECOMPOSITIONS, {Q0: "They went to the river."}, cuts={"They went to the river.": "the river"})
        result, m4, _ = self._m4_then_arm(reader, hotpot_unit(0))
        self.assertEqual([r.chunk.chunk_id for r in result.retrieved], [r.chunk.chunk_id for r in m4.retrieved])
        self.assertEqual([r.chunk.chunk_id for r in result.scoring_ranking],
                         [r.chunk.chunk_id for r in m4.scoring_ranking])
        self.assertEqual(asked(reader, settings.READER_PROMPT), [m4.user_prompt])
        self.assertEqual(asked(reader, settings.DECOMPOSE_PROMPT), [])
        self.assertEqual(result.answer, "the river")  # ours' cut
        self.assertEqual(result.extra["ours_ablation"], "m4_evidence")
        self.assertEqual(result.extra["ours_code"], om.code_fingerprint("m4_evidence"))
        self.assertEqual(result.extra["ours_n_llm_calls"], 2)  # the reader, then the cut
        self.assertIn("m4_non_leaf_share", result.extra)

    def test_a_refusal_is_asked_again_on_m4s_evidence(self):
        reader = FakeReader(DECOMPOSITIONS, {Q1: settings.REFUSAL}, reasks={Q1: "the castle"})
        result, m4, _ = self._m4_then_arm(reader, hotpot_unit(1), question=Q1)
        self.assertEqual(asked(reader, settings.READER_REASK_PROMPT), [m4.user_prompt])
        self.assertEqual(result.answer, "the castle")

    def test_it_never_builds_a_tree(self):
        reader = FakeReader(DECOMPOSITIONS, ANSWERS)
        with self.assertRaisesRegex(SystemExit, "reads M4's own trees"):
            self._m4_then_arm(reader, hotpot_unit(0), build_m4=False)

    def test_a_corpus_m4s_filter_empties_is_read_as_m4_reads_it(self):
        reader = FakeReader(DECOMPOSITIONS, {Q0: settings.REFUSAL})
        result, _, cache = self._m4_then_arm(reader, short_unit(), build_m4=False)
        self.assertEqual(result.retrieved, [])
        self.assertTrue(result.extra["empty_corpus"])
        self.assertFalse(any(cache.rglob("manifest.json")))


class TestTheAblationCell(unittest.TestCase):
    """An arm's cell: the runner's own command with the arm in its environment, into the
    ablation's bank, one directory per arm, reading the full round's trees (M4's for the
    fairness arm)."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.bank, self.local = self.root / "drive" / dev_ours.ABLATION_BANK, self.root / "local"
        self.cache = self.root / dev_ours.FULL_CACHE
        self.patches = [mock.patch.dict("scripts.report_ours.FULL_CODE", {"ours_v20_full": "f" * 16}),
                        mock.patch.dict("scripts.report_ours.SAME_OUTPUTS", {om.BASE_FINGERPRINT: "f" * 16}),
                        mock.patch("src.paths.cache_dir", lambda: self.cache)]
        for p in self.patches:
            p.start()
        self.calls = []

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.td.cleanup()

    def _runner(self, arm):
        def run(command, cwd, env):
            self.calls.append((command, env))
            out = Path(command[command.index("--output") + 1])
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"query_id": "q0", "metadata": {"ours_code": om.code_fingerprint(arm)}}) + "\n")
            out.with_suffix(".summary.json").write_text("{}", encoding="utf-8")
            return SimpleNamespace(returncode=0)
        return run

    def _cell(self, arm, benchmark="hotpotqa_full", bank=None):
        with contextlib.redirect_stdout(io.StringIO()):
            dev_ours.ablation_cell(arm, benchmark, bank or self.bank, self.local, run=self._runner(arm))

    def test_the_runners_command_with_the_arm_in_its_environment(self):
        self._cell("no_tree")
        command, env = self.calls[0]
        self.assertEqual(command[command.index("--system") + 1], "OURS")
        self.assertEqual(command[command.index("--benchmark") + 1], "hotpotqa_full")
        self.assertEqual(command[command.index("--split") + 1], "validation")
        self.assertEqual(command[command.index("--generator") + 1], settings.READER)
        self.assertEqual(command[-1], "--resume")
        self.assertEqual(env["THESIS_OURS_ABLATION"], "no_tree")
        self.assertNotIn("THESIS_OURS_ABLATION", os.environ)
        self.assertEqual(Path(command[command.index("--output") + 1]),
                         self.local / "no_tree" / "hotpotqa_full_OURS_validation.jsonl")
        self.assertEqual(sorted(p.name for p in (self.bank / "no_tree").iterdir()),
                         ["hotpotqa_full_OURS_validation.jsonl", "hotpotqa_full_OURS_validation.summary.json"])

    def test_a_finished_cell_is_not_run_again(self):
        self._cell("no_cut")
        self._cell("no_cut")
        self.assertEqual(len(self.calls), 1)

    def test_removals_on_hotpotqa_the_fairness_arm_on_both(self):
        with self.assertRaisesRegex(SystemExit, "runs on hotpotqa_full"):
            self._cell("no_tree", "narrativeqa_test")
        with mock.patch("src.paths.cache_dir", lambda: self.root / "cache_baselines_full"):
            self._cell("m4_evidence", "narrativeqa_test")
            self._cell("m4_evidence", "hotpotqa_full")
        command = self.calls[0][0]
        self.assertEqual(command[command.index("--split") + 1], "test")
        self.assertEqual(sorted(p.name for p in (self.bank / "m4_evidence").iterdir() if p.suffix == ".jsonl"),
                         ["hotpotqa_full_OURS_validation.jsonl", "narrativeqa_test_OURS_test.jsonl"])

    def test_each_arm_in_its_own_cache(self):
        with self.assertRaisesRegex(SystemExit, "cache_baselines_full"):
            self._cell("m4_evidence")
        for cache in ("cache", "cache_baselines_full", "cache_ours_dev"):
            with mock.patch("src.paths.cache_dir", lambda: self.root / cache):
                with self.assertRaisesRegex(SystemExit, "cache_ours_full"):
                    self._cell("no_tree")
        self.assertEqual(self.calls, [])

    def test_only_the_ablations_bank_a_known_arm_and_the_full_rounds_model(self):
        with self.assertRaisesRegex(SystemExit, dev_ours.ABLATION_BANK):
            self._cell("no_tree", bank=self.root / "drive" / "ours_v20_full")
        with self.assertRaisesRegex(SystemExit, "unknown ablation"):
            self._cell("no_such")
        with mock.patch.dict("scripts.report_ours.SAME_OUTPUTS", {}, clear=True):
            with self.assertRaisesRegex(SystemExit, "Check out its commit"):
                self._cell("no_tree")
        self.assertEqual(self.calls, [])

    def test_refused_in_a_process_already_under_an_arm(self):
        with mock.patch.object(settings, "ABLATION", "no_tree"):
            with self.assertRaisesRegex(SystemExit, "THESIS_OURS_ABLATION"):
                self._cell("no_tree")
        self.assertEqual(self.calls, [])

    def test_rows_of_another_arm_are_not_resumed(self):
        rows = self.local / "no_tree" / "hotpotqa_full_OURS_validation.jsonl"
        rows.parent.mkdir(parents=True)
        rows.write_text(json.dumps({"metadata": {"ours_code": om.code_fingerprint("no_cut")}}) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "REFUSED"):
            self._cell("no_tree")
        self.assertEqual(self.calls, [])

    def test_the_main_cell_refuses_under_an_arm(self):
        with mock.patch.object(om, "CODE_FINGERPRINT", om.code_fingerprint("no_tree")):
            with self.assertRaisesRegex(SystemExit, "Check out its commit"):
                dev_ours.scored_cell("hotpotqa_full", self.root / "drive" / "ours_v20_full", self.local,
                                     run=lambda *a, **k: None)


class TestTheArmsTrees(unittest.TestCase):
    """Every tree an arm will read, checked before its hours; a tree Drive lost is rebuilt by
    the builder that built the rest, under the same key, into the same cache."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.units = [hotpot_unit(0), hotpot_unit(1),
                      SimpleNamespace(corpus_id="short", corpus=short_unit().corpus)]

    def tearDown(self):
        self.td.cleanup()

    def _trees(self, arm, cache, build=False, units=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            counts = dev_ours.ablation_trees(arm, "hotpotqa_full", build=build, units=units or self.units,
                                             check_env=lambda lockfile: None)
        return counts, out.getvalue()

    def test_the_fairness_arm_finds_m4s_missing_tree_and_builds_nothing(self):
        cache = self.root / dev_ours.BASELINES_FULL_CACHE
        with ours_fakes(cache, FakeReader(DECOMPOSITIONS, ANSWERS)):
            RaptorSystem(llama_config()).index_items(hotpot_unit(0).corpus)
            before = sorted(cache.rglob("manifest.json"))
            counts, out = self._trees("m4_evidence", cache)
            self.assertEqual(counts, {"units": 3, "warm": 1, "no_tree_needed": 1, "missing": 1, "built": 0})
            self.assertIn("hotpot::1: missing", out)
            self.assertIn("no directory", out)
            self.assertEqual(sorted(cache.rglob("manifest.json")), before)

    def test_build_makes_m4s_tree_where_the_fairness_arm_reads_it(self):
        cache = self.root / dev_ours.BASELINES_FULL_CACHE
        reader = FakeReader(DECOMPOSITIONS, {Q1: "They went to the castle."})
        with ours_fakes(cache, reader):
            RaptorSystem(llama_config()).index_items(hotpot_unit(0).corpus)
            kept = next(cache.rglob("manifest.json"))
            stamp = kept.stat().st_mtime_ns
            counts, out = self._trees("m4_evidence", cache, build=True)
            self.assertEqual(counts["built"], 1)
            self.assertIn("hotpot::1: built", out)
            self.assertEqual(kept.stat().st_mtime_ns, stamp)  # a warm tree is never touched
            # M4's own key: M4 finds it warm, and the arm reads it without refusing.
            self.assertTrue(RaptorSystem(llama_config()).substrate_warm_path(hotpot_unit(1).corpus))
            with mock.patch.multiple(settings, **om.ablation_settings("m4_evidence")):
                system = om.OursSystem(config=llama_config())
                system.index_items(hotpot_unit(1).corpus)
            self.assertEqual(self._trees("m4_evidence", cache)[0]["missing"], 0)

    def test_a_partial_directory_says_what_it_lacks(self):
        cache = self.root / dev_ours.BASELINES_FULL_CACHE
        with ours_fakes(cache, FakeReader(DECOMPOSITIONS, ANSWERS)):
            m4 = RaptorSystem(llama_config())
            m4.index_items(hotpot_unit(1).corpus)
            manifest = next(cache.rglob("manifest.json"))
            manifest.unlink()
            (manifest.parent / "collapsed.index").unlink()
            counts, out = self._trees("m4_evidence", cache, units=[hotpot_unit(1)])
            self.assertEqual(counts["missing"], 1)
            self.assertIn("lacks manifest.json, collapsed.index", out)

    def test_a_removal_reads_and_builds_ours_trees_in_the_full_rounds_cache(self):
        cache = self.root / dev_ours.FULL_CACHE
        with ours_fakes(cache, FakeReader(DECOMPOSITIONS, ANSWERS)):
            om.OursSystem(config=llama_config()).index_items(hotpot_unit(0).corpus)
            counts, _ = self._trees("no_tree", cache)
            # The short unit has a tree of its own in the full round (M4's filter lifted).
            self.assertEqual((counts["warm"], counts["missing"], counts["no_tree_needed"]), (1, 2, 0))
            counts, _ = self._trees("no_tree", cache, build=True)
            self.assertEqual(counts["built"], 2)
            with mock.patch.multiple(settings, **om.ablation_settings("no_tree")):
                for unit in self.units:
                    om.OursSystem(config=llama_config()).index_items(unit.corpus)

    def test_the_wrong_cache_arm_or_benchmark_is_refused(self):
        with ours_fakes(self.root / dev_ours.FULL_CACHE, FakeReader(DECOMPOSITIONS, ANSWERS)):
            with self.assertRaisesRegex(SystemExit, "cache_baselines_full"):
                self._trees("m4_evidence", None)
            with self.assertRaisesRegex(SystemExit, "unknown ablation"):
                self._trees("no_such", None)
            with self.assertRaisesRegex(SystemExit, "runs on hotpotqa_full"):
                dev_ours.ablation_trees("no_tree", "narrativeqa_test", units=self.units)
            with mock.patch.object(settings, "ABLATION", "no_tree"):
                with self.assertRaisesRegex(SystemExit, "THESIS_OURS_ABLATION"):
                    self._trees("no_tree", None)
            self.assertFalse(any((self.root / dev_ours.FULL_CACHE).rglob("manifest.json")))


if __name__ == "__main__":
    unittest.main()
