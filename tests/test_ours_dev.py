"""Pins ours' development tooling: the held-out draws never touch a
registered question or story, the census reads the trees without building,
the numbers come from the rows as the report reads them, and development
runs refuse the banked cache."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts import dev_ours
from src.eval.narrativeqa import select_units
from src.eval.sampling import subsample_indices
from tests.test_ours_smoke import (
    ANSWERS,
    DECOMPOSITIONS,
    FakeReader,
    TwoHotpotUnits,
    ours_fakes,
    run_cell,
)


def _hotpot_rows(n: int) -> list[dict]:
    """Rows in the HotpotQA distractor schema, one question each."""
    return [{"id": f"id{i}", "question": f"Question {i}?", "answer": "yes",
             "type": "bridge", "level": "hard",
             "supporting_facts": {"title": [f"T{i}a"], "sent_id": [0]},
             "context": {"title": [f"T{i}a", f"T{i}b"],
                         "sentences": [["Sentence one of a.", "Two."],
                                       ["Sentence of b."]]}}
            for i in range(n)]


def _story_rows(n_stories: int) -> list[dict]:
    """NarrativeQA rows: two questions per story."""
    rows = []
    for s in range(n_stories):
        doc = {"id": f"s{s}", "text": f"Story text {s}. " * 20, "kind": "gutenberg",
               "url": "", "summary": {"title": f"Story {s}"}}
        for q in range(2):
            rows.append({"document": doc, "question": {"text": f"Who {s} {q}?"},
                         "answers": [{"text": "someone"}]})
    return rows


class TestHeldOutDraws(unittest.TestCase):
    """Development data comes only from outside the registered samples."""

    def test_question_draw_avoids_the_registered_thousand(self):
        draw = dev_ours.held_out_indices(7405)
        self.assertEqual(len(draw), dev_ours.N_DEV_QUESTIONS)
        self.assertEqual(len(set(draw)), len(draw))
        self.assertFalse(set(draw) & set(subsample_indices(7405, 1000)))
        self.assertEqual(draw, dev_ours.held_out_indices(7405))

    def test_hotpotqa_loader_yields_the_held_out_questions(self):
        from datasets import Dataset

        rows = _hotpot_rows(1500)
        printed = io.StringIO()
        with mock.patch("datasets.load_dataset",
                        return_value=Dataset.from_list(rows)), \
                contextlib.redirect_stdout(printed):
            units = list(dev_ours.HeldOutHotpotQA().iter_eval_units(split="validation"))
            pooled = list(dev_ours.HeldOutHotpotQAPooled()
                          .iter_eval_units(split="validation"))
        # The loader's own line names the registered seed; ours says what was drawn.
        self.assertIn(f"seed {dev_ours.DEV_SEED}", printed.getvalue())
        expected = [f"hotpot::id{i}" for i in dev_ours.held_out_indices(1500)]
        self.assertEqual([u.corpus_id for u in units], expected)
        registered = {f"hotpot::id{i}" for i in subsample_indices(1500, 1000)}
        self.assertFalse(registered & set(expected))
        self.assertEqual(len(pooled), 3)

    def test_narrativeqa_loader_avoids_the_registered_forty(self):
        loader = dev_ours.HeldOutNarrativeQA()
        with mock.patch.object(loader, "_load_split", return_value=_story_rows(115)):
            units = list(loader.iter_eval_units(split="validation"))
        ids = [u.corpus_id for u in units]
        registered = set(select_units([f"s{i}" for i in range(115)], None))
        self.assertEqual(len(ids), dev_ours.N_DEV_STORIES)
        self.assertFalse(registered & set(ids))
        self.assertEqual(loader.stats["n_queries"], 2 * dev_ours.N_DEV_STORIES)


class TestLaterDraws(unittest.TestCase):
    """Draws b and c come from what the registered sample and draw a left, and never meet."""

    def test_questions_never_overlap(self):
        n = 7405
        registered = set(subsample_indices(n, 1000))
        first = set(dev_ours.held_out_indices(n))
        b = dev_ours.later_indices(n, "b")
        c = dev_ours.later_indices(n, "c")
        self.assertEqual((len(b), len(c)), (dev_ours.N_LATER_QUESTIONS["b"], dev_ours.N_LATER_QUESTIONS["c"]))
        self.assertEqual(len(set(b)), len(b))
        self.assertFalse(set(b) & registered)
        self.assertFalse(set(b) & first)
        self.assertFalse(set(c) & registered)
        self.assertFalse(set(c) & first)
        self.assertFalse(set(b) & set(c))

    def test_a_draw_does_not_move(self):
        self.assertEqual(dev_ours.later_indices(7405, "b"), dev_ours.later_indices(7405, "b"))

    def test_the_first_draw_stays_as_it_was(self):
        self.assertEqual(dev_ours.question_indices(7405, "a"), dev_ours.held_out_indices(7405))

    def test_hotpotqa_loaders_yield_the_draw(self):
        from datasets import Dataset

        rows = _hotpot_rows(3000)
        with mock.patch("datasets.load_dataset", return_value=Dataset.from_list(rows)), \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            units = list(dev_ours.DRAWS["b"]["hotpotqa"]().iter_eval_units(split="validation"))
            pooled = list(dev_ours.DRAWS["b"]["hotpotqa_pooled"]().iter_eval_units(split="validation"))
        expected = [f"hotpot::id{i}" for i in dev_ours.later_indices(3000, "b")]
        self.assertEqual([u.corpus_id for u in units], expected)
        self.assertEqual(sum(len(u.queries) for u in pooled), len(expected))
        self.assertIn(f"seed {dev_ours.LATER_SEED}", printed.getvalue())

    def test_a_later_draw_goes_without_a_gold_the_scorer_refuses(self):
        from datasets import Dataset

        rows = _hotpot_rows(3000)
        bad = dev_ours.later_indices(3000, "b")[0]
        rows[bad]["answer"] = "!!!"
        with mock.patch("datasets.load_dataset", return_value=Dataset.from_list(rows)), \
                contextlib.redirect_stdout(io.StringIO()):
            units = list(dev_ours.DRAWS["b"]["hotpotqa"]().iter_eval_units(split="validation"))
        ids = [u.corpus_id for u in units]
        self.assertNotIn(f"hotpot::id{bad}", ids)
        self.assertEqual(len(ids), len(dev_ours.later_indices(3000, "b")) - 1)

    def test_narrativeqa_draws_share_no_story_with_anything(self):
        def stories(draw):
            loader = dev_ours.DRAWS[draw]["narrativeqa"]()
            with mock.patch.object(loader, "_load_split", return_value=_story_rows(115)):
                units = list(loader.iter_eval_units(split="validation"))
            self.assertEqual(loader.stats["n_stories"], len(units))
            return {u.corpus_id for u in units}
        a, b, c = stories("a"), stories("b"), stories("c")
        registered = set(select_units([f"s{i}" for i in range(115)], None))
        self.assertEqual((len(b), len(c)), (dev_ours.N_LATER_STORIES["b"], dev_ours.N_LATER_STORIES["c"]))
        for one, other in ((a, b), (a, c), (b, c), (b, registered), (c, registered)):
            self.assertFalse(one & other)


class TestKeptOnDrive(unittest.TestCase):
    """Long cells write to the VM's disk: Drive saves a file only when it is closed."""

    def test_without_a_local_dir_nothing_moves(self):
        with tempfile.TemporaryDirectory() as td:
            drive = Path(td) / "v0" / "cell.jsonl"
            with dev_ours.kept_on_drive(drive, None) as path:
                self.assertEqual(path, drive)

    def test_the_finished_file_lands_on_drive_and_the_backup_goes(self):
        with tempfile.TemporaryDirectory() as td:
            drive = Path(td) / "drive" / "v0" / "cell.jsonl"
            drive.parent.mkdir(parents=True)
            with dev_ours.kept_on_drive(drive, Path(td) / "vm", every=0.01) as path:
                self.assertNotEqual(path, drive)
                path.write_text("row\n", encoding="utf-8")
                deadline = time.time() + 5
                while not dev_ours.backup_of(drive).exists() and time.time() < deadline:
                    time.sleep(0.01)
                self.assertTrue(dev_ours.backup_of(drive).exists())
            self.assertEqual(drive.read_text(encoding="utf-8"), "row\n")
            self.assertFalse(dev_ours.backup_of(drive).exists())

    def test_a_copy_reaches_drive_while_the_file_is_open(self):
        with tempfile.TemporaryDirectory() as td:
            drive = Path(td) / "drive" / "v0" / "cell.jsonl"
            drive.parent.mkdir(parents=True)
            with dev_ours.kept_on_drive(drive, Path(td) / "vm", every=0.01) as path:
                path.write_text("row\n", encoding="utf-8")
                deadline = time.time() + 5
                while not dev_ours.backup_of(drive).exists() and time.time() < deadline:
                    time.sleep(0.01)
                self.assertEqual(dev_ours.backup_of(drive).read_text(encoding="utf-8"), "row\n")

    def test_a_dead_run_leaves_the_backup_and_no_final_file(self):
        with tempfile.TemporaryDirectory() as td:
            drive = Path(td) / "drive" / "v0" / "cell.jsonl"
            drive.parent.mkdir(parents=True)
            with self.assertRaises(RuntimeError):
                with dev_ours.kept_on_drive(drive, Path(td) / "vm", every=60) as path:
                    path.write_text("row\n", encoding="utf-8")
                    raise RuntimeError("session died")
            self.assertFalse(drive.exists())
            self.assertEqual(dev_ours.backup_of(drive).read_text(encoding="utf-8"), "row\n")

    def test_a_new_session_starts_from_the_backup(self):
        with tempfile.TemporaryDirectory() as td:
            drive = Path(td) / "drive" / "v0" / "cell.jsonl"
            drive.parent.mkdir(parents=True)
            dev_ours.backup_of(drive).write_text("old row\n", encoding="utf-8")
            with dev_ours.kept_on_drive(drive, Path(td) / "new_vm", every=60) as path:
                self.assertEqual(path.read_text(encoding="utf-8"), "old row\n")

    def test_a_failed_copy_does_not_stop_the_later_ones(self):
        """A full Drive (2026-12-01) made one copy fail, and the copier stopped for good. It must
        say so and try again at the next interval, so the copies resume once Drive has room."""
        real = dev_ours._copy_whole
        calls = {"n": 0}

        def flaky(source, target):
            calls["n"] += 1
            if calls["n"] <= 2 and target.name.endswith(".bak"):
                raise OSError(28, "No space left on device")
            real(source, target)

        with tempfile.TemporaryDirectory() as td:
            drive = Path(td) / "drive" / "v0" / "cell.jsonl"
            drive.parent.mkdir(parents=True)
            out = io.StringIO()
            with mock.patch.object(dev_ours, "_copy_whole", flaky), contextlib.redirect_stdout(out):
                with dev_ours.kept_on_drive(drive, Path(td) / "vm", every=0.01) as path:
                    path.write_text("row\n", encoding="utf-8")
                    deadline = time.time() + 5
                    while not dev_ours.backup_of(drive).exists() and time.time() < deadline:
                        time.sleep(0.01)
                    self.assertEqual(dev_ours.backup_of(drive).read_text(encoding="utf-8"), "row\n")
            self.assertIn("No space left on device", out.getvalue())
            self.assertEqual(drive.read_text(encoding="utf-8"), "row\n")


class TestNoGold(unittest.TestCase):
    """The held-out questions with their gold paragraphs gone: nothing in the corpus answers them."""

    def _units(self, loader):
        from datasets import Dataset

        with mock.patch("datasets.load_dataset",
                        return_value=Dataset.from_list(_hotpot_rows(1500))), \
                contextlib.redirect_stdout(io.StringIO()):
            return list(loader().iter_eval_units(split="validation"))

    def test_only_the_gold_paragraphs_go(self):
        for name in ("hotpotqa", "hotpotqa_pooled"):
            whole = self._units(dev_ours.HELD_OUT[name])
            gone = self._units(dev_ours.NO_GOLD[name])
            self.assertEqual(len(gone), len(whole), name)
            for a, b in zip(whole, gone):
                gold = {doc for q in a.queries for doc in dev_ours.gold_documents(q)}
                self.assertTrue(gold, name)
                self.assertEqual(b.corpus, tuple(i for i in a.corpus if str(i.parent_id) not in gold))
                self.assertLess(len(b.corpus), len(a.corpus), name)

    def test_the_questions_and_their_gold_stay(self):
        for name in ("hotpotqa", "hotpotqa_pooled"):
            whole, gone = self._units(dev_ours.HELD_OUT[name]), self._units(dev_ours.NO_GOLD[name])
            self.assertEqual([u.queries for u in gone], [u.queries for u in whole], name)

    def test_a_unit_is_not_taken_for_the_whole_one(self):
        whole, gone = self._units(dev_ours.HELD_OUT["hotpotqa"]), self._units(dev_ours.NO_GOLD["hotpotqa"])
        self.assertFalse({u.corpus_id for u in whole} & {u.corpus_id for u in gone})

    def test_a_unit_left_empty_is_skipped(self):
        from datasets import Dataset

        rows = _hotpot_rows(1500)
        for row in rows:
            row["context"] = {"title": [row["context"]["title"][0]],
                              "sentences": [row["context"]["sentences"][0]]}
        with mock.patch("datasets.load_dataset", return_value=Dataset.from_list(rows)), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(list(dev_ours.NO_GOLD["hotpotqa"]().iter_eval_units(split="validation")), [])

    def test_narrativeqa_has_no_documents_to_take_out(self):
        self.assertNotIn("narrativeqa", dev_ours.NO_GOLD)
        with self.assertRaises(SystemExit) as caught:
            dev_ours.dev_run("narrativeqa", "v0", Path("requirements.lock"), False, no_gold=True)
        self.assertIn("gold", str(caught.exception))


class TestNumbers(unittest.TestCase):
    """The numbers a cell's rows give, as the report and the dev log read them."""

    def test_recall_is_not_padded(self):
        self.assertEqual(dev_ours.recall_at(["a"], {"a", "b"}, 5), 0.5)
        self.assertEqual(dev_ours.recall_at([], {"a"}, 5), 0.0)
        self.assertEqual(dev_ours.recall_at(["c", "a", "x", "y", "z", "b"],
                                            {"a", "b"}, 5), 0.5)

    def test_numbers_from_smoke_rows(self):
        with tempfile.TemporaryDirectory() as td:
            rows = run_cell(Path(td) / "cache", Path(td) / "o.jsonl")
        golds, docs = dev_ours.golds_of(TwoHotpotUnits())
        n = dev_ours.ours_numbers(rows, golds, docs)
        self.assertEqual(n["n_rows"], 2)
        self.assertEqual(n["parse_failure_rate"], 0.5)
        self.assertEqual(n["mean_llm_calls"], 6.0)
        self.assertEqual(n["section_detector_share"], {"fixed": 1.0})
        self.assertEqual(len(n["code"]), 1)
        self.assertEqual(n["em"], 0.5)
        expected = sum(dev_ours.recall_at(r["metadata"]["ours_doc_ranking"],
                                          docs[r["query_id"]], 5) for r in rows) / 2
        self.assertEqual(n["recall_at_5"], expected)
        self.assertEqual(n["map_at_10"],
                         sum(r["retrieval"]["map_at_k"]["10"] for r in rows) / 2)


def _answer_row(qid, value, predicted, abstained=False):
    """A row reduced to what the version comparison reads."""
    return {"query_id": qid, "predicted_answer": predicted,
            "answer": {"value": value, "method": "token_f1",
                       "metadata": {"abstained": abstained}}}


class TestCompareVersions(unittest.TestCase):
    """Two versions compared question by question."""

    def test_paired_deltas_and_changed_answers(self):
        golds = {f"q{i}": ("Paris",) for i in range(40)}
        a = [_answer_row(f"q{i}", 0.0, "No answer available.", True)
             for i in range(40)]
        b = [_answer_row(f"q{i}", 1.0, "Paris") if i < 30 else a[i]
             for i in range(40)]
        out = dev_ours.compare_versions(a, b, golds)
        self.assertEqual(out["n"], 40)
        self.assertEqual(out["n_answers_changed"], 30)
        self.assertEqual(out["f1"]["delta"], 0.75)
        self.assertEqual(out["em"]["delta"], 0.75)
        self.assertEqual((out["refusal_a"], out["refusal_b"]), (1.0, 0.25))
        self.assertLess(out["f1"]["p"], 0.001)
        self.assertGreater(out["f1"]["ci"][0], 0.0)

    def test_identical_versions_show_no_difference(self):
        golds = {"q0": ("Paris",), "q1": ("Rome",)}
        rows = [_answer_row("q0", 1.0, "Paris"), _answer_row("q1", 0.0, "Oslo")]
        out = dev_ours.compare_versions(rows, rows, golds)
        self.assertEqual((out["f1"]["delta"], out["f1"]["p"], out["n_answers_changed"]),
                         (0.0, 1.0, 0))


class TestInspect(unittest.TestCase):
    """The answer-side breakdown read from a cell's rows."""

    def test_breakdown_from_smoke_rows(self):
        with tempfile.TemporaryDirectory() as td:
            rows = run_cell(Path(td) / "cache", Path(td) / "o.jsonl")
        golds, docs = dev_ours.golds_of(TwoHotpotUnits())
        report, samples = dev_ours.inspect_rows(rows, golds, docs, n_samples=2)
        # Unit 0 answers "the river" (F1 1.0); unit 1 refuses.
        self.assertEqual(report["abstained_share"], 0.5)
        self.assertEqual(report["exact_refusal_share"], 0.5)
        self.assertEqual(report["f1_answered"], 1.0)
        self.assertEqual(report["answer_words_mean"], 2.5)
        self.assertEqual(report["f1_by_type"], {"bridge": [2, 0.5]})
        self.assertEqual(report["f1_by_n_aspects"], {"1": [1, 0.0], "2": [1, 1.0]})
        self.assertEqual(report["map_at_10"],
                         sum(r["retrieval"]["map_at_k"]["10"] for r in rows) / 2)
        self.assertEqual([s["query_id"] for s in samples], ["q0", "q1"])
        self.assertEqual(samples[1]["predicted"], "No answer available.")


class TestCensus(unittest.TestCase):
    """The census counts warm trees under the recorded topology string."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.p11 = self.root / "p11"
        self.p11.mkdir()
        self.cache = self.root / "cache"
        # Build the first unit's tree only, as an earlier M4 cell would have.
        unit = TwoHotpotUnits().units[0]
        with ours_fakes(self.cache, FakeReader(DECOMPOSITIONS, ANSWERS)):
            from ours.model import OursSystem
            OursSystem(config=dev_ours.llama_config()).index_items(unit.corpus)

    def tearDown(self):
        self.td.cleanup()

    def _summary(self, env):
        (self.p11 / "hotpotqa_M4_validation.summary.json").write_text(
            json.dumps({"tree_build_env": env, "model_revisions": {"revisions": {}}}),
            encoding="utf-8")

    def _census(self):
        out = io.StringIO()
        with mock.patch.dict("src.eval.runner.BENCHMARK_REGISTRY",
                             {"hotpotqa": TwoHotpotUnits}), \
                mock.patch("src.paths.cache_dir", return_value=self.cache), \
                contextlib.redirect_stdout(out):
            env = dev_ours.census(self.p11, benchmarks=("hotpotqa",))
        return env, out.getvalue()

    def test_counts_warm_and_cold_without_building(self):
        self._summary("test-env")
        files_before = sorted(self.cache.rglob("*"))
        env, text = self._census()
        self.assertEqual(env, "test-env")
        self.assertIn("hotpotqa: 1 units warm, 1 to build", text)
        self.assertEqual(sorted(self.cache.rglob("*")), files_before)

    def test_another_topology_finds_nothing(self):
        self._summary("other-env")
        _, text = self._census()
        self.assertIn("hotpotqa: 0 units warm, 2 to build", text)


class _ShortUnits(TwoHotpotUnits):
    """The smoke test's two units, each with one more document under M4's filter."""

    def __init__(self) -> None:
        from tests.test_ours_short_documents import unit_with_short_document

        super().__init__()
        self.units = [unit_with_short_document(0), unit_with_short_document(1)]


class TestCensusOursTrees(unittest.TestCase):
    """The census also counts the trees ours builds for itself, and builds none."""

    def test_counts_ours_own_trees(self):
        from ours import config as settings
        from ours.model import OursSystem

        with tempfile.TemporaryDirectory() as td:
            p11, cache = Path(td) / "p11", Path(td) / "cache"
            p11.mkdir()
            (p11 / "hotpotqa_M4_validation.summary.json").write_text(
                json.dumps({"tree_build_env": "test-env", "model_revisions": {"revisions": {}}}),
                encoding="utf-8")
            # Ours' own tree for the first unit only, as a scored cell would build it.
            with ours_fakes(cache, FakeReader(DECOMPOSITIONS, ANSWERS)):
                OursSystem(config=dev_ours.llama_config()).index_items(_ShortUnits().units[0].corpus)
            files_before = sorted(cache.rglob("*"))
            out = io.StringIO()
            with mock.patch.dict("src.eval.runner.BENCHMARK_REGISTRY", {"hotpotqa": _ShortUnits}), \
                    mock.patch("src.paths.cache_dir", return_value=cache), \
                    mock.patch.object(settings, "TREE_BUILD_ENV", "test-env"), \
                    contextlib.redirect_stdout(out):
                dev_ours.census(p11, benchmarks=("hotpotqa",))
            self.assertEqual(sorted(cache.rglob("*")), files_before)
        text = out.getvalue()
        self.assertIn("hotpotqa: 0 units warm, 2 to build", text)
        self.assertIn("hotpotqa: ours' own tree on 2 units (2 documents under M4's filter): "
                      "1 warm, 1 to build", text)

    def test_a_unit_with_none_reads_m4s_tree_and_is_not_counted(self):
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            p11 = Path(td) / "p11"
            p11.mkdir()
            (p11 / "hotpotqa_M4_validation.summary.json").write_text(
                json.dumps({"tree_build_env": "e", "model_revisions": {"revisions": {}}}),
                encoding="utf-8")
            with mock.patch.dict("src.eval.runner.BENCHMARK_REGISTRY", {"hotpotqa": TwoHotpotUnits}), \
                    mock.patch("src.paths.cache_dir", return_value=Path(td) / "cache"), \
                    contextlib.redirect_stdout(out):
                dev_ours.census(p11, benchmarks=("hotpotqa",))
        self.assertIn("hotpotqa: ours' own tree on 0 units (0 documents under M4's filter): "
                      "0 warm, 0 to build", out.getvalue())


class TestOwnTrees(unittest.TestCase):
    """Ours' own trees built ahead of a scored cell, with nothing but M4's builder loaded,
    are the trees the cell then reads warm."""

    def test_built_with_the_builder_alone_and_read_warm_by_the_cell(self):
        from ours.model import OursSystem

        def never(*args, **kwargs):
            raise AssertionError("bge-m3 or the reranker loaded while building trees")

        with tempfile.TemporaryDirectory() as td:
            cache = Path(td) / "cache"
            with ours_fakes(cache, FakeReader(DECOMPOSITIONS, ANSWERS)), \
                    mock.patch.dict("src.eval.runner.BENCHMARK_REGISTRY", {"hotpotqa": _ShortUnits}), \
                    mock.patch("ours.model.add_second_vectors", never), \
                    mock.patch("ours.model.cross_encoder_scores", never), \
                    contextlib.redirect_stdout(io.StringIO()):
                first = dev_ours.build_own_trees("hotpotqa", check_env=lambda lockfile: None)
                again = dev_ours.build_own_trees("hotpotqa", check_env=lambda lockfile: None)
            self.assertEqual(first, {"units": 2, "warm": 0, "built": 2})
            self.assertEqual(again, {"units": 2, "warm": 2, "built": 0})
            # Nothing of M4's namespace: these units take ours' own tree.
            self.assertFalse(any("M4_RAPTOR" in str(p) for p in cache.rglob("*")))
            with ours_fakes(cache, FakeReader(DECOMPOSITIONS, ANSWERS)):
                system = OursSystem(config=dev_ours.llama_config())
                for unit in _ShortUnits().units:
                    system.index_items(unit.corpus)
                    self.assertTrue(system.tree_cache_hit)

    def test_a_unit_with_no_short_document_is_left_to_m4s_tree(self):
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td) / "cache"
            with ours_fakes(cache, FakeReader(DECOMPOSITIONS, ANSWERS)), \
                    mock.patch.dict("src.eval.runner.BENCHMARK_REGISTRY", {"hotpotqa": TwoHotpotUnits}), \
                    contextlib.redirect_stdout(io.StringIO()):
                counts = dev_ours.build_own_trees("hotpotqa", check_env=lambda lockfile: None)
            self.assertEqual(counts, {"units": 0, "warm": 0, "built": 0})
            self.assertEqual(list(cache.rglob("*.json")), [])

    def test_the_environment_is_checked_first(self):
        def refuse(lockfile):
            raise SystemExit("[pin] REFUSED")

        with self.assertRaisesRegex(SystemExit, "pin"):
            dev_ours.build_own_trees("hotpotqa", check_env=refuse)


class TestScoredCell(unittest.TestCase):
    """A scored cell: the runner's command into a frozen round's bank, on the VM's disk with
    Drive copies; a finished cell is never run again; MultiHop last; the frozen model only."""

    def setUp(self):
        from ours.model import CODE_FINGERPRINT

        self.td = tempfile.TemporaryDirectory()
        root = Path(self.td.name)
        self.bank, self.local = root / "drive" / "ours_v99", root / "local"
        self.code = CODE_FINGERPRINT
        self.frozen = mock.patch.dict("scripts.report_ours.FROZEN_CODE", {"ours_v99": self.code})
        self.frozen.start()
        self.commands = []

    def tearDown(self):
        self.frozen.stop()
        self.td.cleanup()

    def _runner(self, returncode=0, rows=2):
        """Writes rows (and a summary, when it succeeds) where the command says, as the runner does."""
        def run(command, cwd):
            self.commands.append(command)
            out = Path(command[command.index("--output") + 1])
            with out.open("a", encoding="utf-8") as f:
                for i in range(rows):
                    f.write(json.dumps({"query_id": f"q{i}", "metadata": {"ours_code": self.code}}) + "\n")
            if not returncode:
                out.with_suffix(".summary.json").write_text("{}", encoding="utf-8")
            return SimpleNamespace(returncode=returncode)
        return run

    def _cell(self, benchmark="hotpotqa", local=True, **kw):
        dev_ours.scored_cell(benchmark, self.bank, self.local if local else None, run=self._runner(**kw))

    def test_the_runners_own_command_on_the_vms_disk(self):
        self._cell()
        command = self.commands[0]
        self.assertEqual(command[1:9], ["-m", "src.eval.runner", "--system", "OURS",
                                        "--benchmark", "hotpotqa", "--split", "validation"])
        self.assertEqual(command[command.index("--generator") + 1], dev_ours.settings.READER)
        self.assertEqual(command[-1], "--resume")
        self.assertEqual(Path(command[command.index("--output") + 1]),
                         self.local / "ours_v99" / "hotpotqa_OURS_validation.jsonl")
        self.assertEqual(sorted(p.name for p in self.bank.iterdir()),
                         ["hotpotqa_OURS_validation.jsonl", "hotpotqa_OURS_validation.summary.json"])

    def test_without_a_local_dir_it_writes_to_the_bank(self):
        self._cell(local=False)
        self.assertEqual(Path(self.commands[0][self.commands[0].index("--output") + 1]),
                         self.bank / "hotpotqa_OURS_validation.jsonl")
        self.assertTrue((self.bank / "hotpotqa_OURS_validation.summary.json").exists())

    def test_a_finished_cell_is_not_run_again(self):
        self._cell()
        self._cell()
        self.assertEqual(len(self.commands), 1)

    def test_a_failed_runner_leaves_its_rows_for_resume_and_no_summary(self):
        with self.assertRaisesRegex(SystemExit, "exited 1"):
            self._cell(returncode=1)
        names = sorted(p.name for p in self.bank.iterdir())
        self.assertEqual(names, ["hotpotqa_OURS_validation.jsonl.bak"])
        # A new session (its local disk empty) starts from the copy and resumes.
        for p in self.local.rglob("*"):
            if p.is_file():
                p.unlink()
        self._cell(rows=1)
        rows = dev_ours.read_rows(self.bank / "hotpotqa_OURS_validation.jsonl")
        self.assertEqual(len(rows), 3)
        self.assertFalse((self.bank / "hotpotqa_OURS_validation.jsonl.bak").exists())

    def test_multihop_runs_last(self):
        with self.assertRaisesRegex(SystemExit, "MultiHop runs last"):
            self._cell("multihop_rag")
        self.assertEqual(self.commands, [])
        for b in ("hotpotqa", "hotpotqa_pooled", "narrativeqa"):
            self._cell(b)
        self._cell("multihop_rag")
        self.assertEqual(len(self.commands), 4)

    def test_only_a_frozen_round_and_its_own_model(self):
        with mock.patch.dict("scripts.report_ours.FROZEN_CODE", {"ours_v99": None}):
            with self.assertRaisesRegex(SystemExit, "not a frozen round"):
                self._cell()
        with mock.patch.dict("scripts.report_ours.FROZEN_CODE", {"ours_v99": "0" * 16}):
            with self.assertRaisesRegex(SystemExit, "Check out its commit"):
                self._cell()
        self.assertEqual(self.commands, [])

    def test_rows_of_another_model_are_not_resumed_over(self):
        self.bank.mkdir(parents=True)
        (self.bank / "hotpotqa_OURS_validation.jsonl.bak").write_text(
            json.dumps({"query_id": "q0", "metadata": {"ours_code": "0" * 16}}) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "holds rows of code"):
            self._cell()
        self.assertEqual(self.commands, [])


class _TwoUnitsNoGold(dev_ours._NoGold, TwoHotpotUnits):
    """The smoke test's units through the real filter."""


class _NoLabels:
    """A MultiHop-shaped question: its text and id, and nothing a label-free check may touch."""

    def __init__(self, query_id, question_text):
        self.query_id, self.question_text = query_id, question_text

    def __getattr__(self, name):
        raise AssertionError(f"the label-free bench read {name}")


class _NewsUnits:
    """A corpus with sources; every scorer raises, as nothing may be scored."""

    name = "multihop_rag"
    stats: dict = {}

    def __init__(self):
        from tests.test_ours_sources import NEWS
        self.corpus = NEWS.corpus

    def iter_eval_units(self, *, split, max_units=None):
        questions = [_NoLabels(f"q{i}", f"Did The Verge report the merger of the firms in week {i}?")
                     for i in range(6)]
        yield SimpleNamespace(corpus_id="news", corpus=self.corpus, queries=tuple(questions))

    def score_answer(self, predicted, query):
        raise AssertionError("the label-free bench scored an answer")

    def score_retrieval(self, retrieved, query, scoring_ranking=None):
        raise AssertionError("the label-free bench scored retrieval")


class TestBench(unittest.TestCase):
    """Retrieval alone, option against option."""

    def _bench(self, root, reader, benchmark="hotpotqa", options=("v14", "v15", "v17"), **kwargs):
        lock = root / "requirements.lock"
        lock.write_text("# lock\nnumpy==0.0.0\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"THESIS_CACHE_DIR": str(root / "cache"),
                                          "THESIS_OUTPUT_DIR": str(root / "out")}), \
                mock.patch.dict(dev_ours.DRAWS["a"], {"hotpotqa": TwoHotpotUnits}), \
                mock.patch("scripts.pin_environment.check_lockfile", return_value=0), \
                ours_fakes(root / "cache", reader), \
                contextlib.redirect_stdout(io.StringIO()):
            return dev_ours.bench(benchmark, "a", list(options), lock, **kwargs)

    def test_every_option_answers_every_question(self):
        with tempfile.TemporaryDirectory() as td:
            report = self._bench(Path(td), FakeReader(DECOMPOSITIONS, ANSWERS))
            self.assertTrue((Path(td) / "out" / "ours_bench" / "hotpotqa_a.json").exists())
        self.assertEqual(sorted(report["per_question"]), ["v14", "v15", "v17"])
        for rows in report["per_question"].values():
            self.assertEqual(sorted(rows), ["q0", "q1"])

    def test_it_measures_what_a_full_run_records(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = run_cell(root / "cache", root / "cell.jsonl")
            report = self._bench(root, FakeReader(DECOMPOSITIONS, ANSWERS), options=("as_is",))
        from ours import config as settings
        for row in rows:
            numbers = report["per_question"]["as_is"][str(row["query_id"])]
            self.assertAlmostEqual(numbers["context_recall"], float(row["retrieval"]["recall"]))
            self.assertAlmostEqual(numbers["map10"], float(row["retrieval"]["map_at_k"]["10"]))
            self.assertEqual(numbers["chunks"], float(row["n_retrieved"]))
            self.assertLessEqual(numbers["chunks"], settings.FINAL_CONTEXT_CHUNKS)

    def test_the_reader_is_asked_once_across_the_options(self):
        with tempfile.TemporaryDirectory() as td:
            once = FakeReader(DECOMPOSITIONS, ANSWERS)
            self._bench(Path(td), once, options=("v15",))
        with tempfile.TemporaryDirectory() as td:
            three = FakeReader(DECOMPOSITIONS, ANSWERS)
            self._bench(Path(td), three, options=("v14", "v15", "v17"))
        self.assertEqual(len(once.prompts), len(three.prompts))

    def test_a_later_session_pays_for_no_reply(self):
        with tempfile.TemporaryDirectory() as td:
            self._bench(Path(td), FakeReader(DECOMPOSITIONS, ANSWERS))
            again = FakeReader(DECOMPOSITIONS, ANSWERS)
            self._bench(Path(td), again)
        self.assertEqual(again.prompts, [])

    def test_no_answer_is_asked_for(self):
        reader = FakeReader(DECOMPOSITIONS, ANSWERS)
        with tempfile.TemporaryDirectory() as td:
            self._bench(Path(td), reader)
        from ours import config as settings
        asked = {s for s, _ in reader.prompts}
        self.assertLessEqual(asked, {settings.DECOMPOSE_PROMPT, settings.PARAPHRASE_PROMPT, settings.HYDE_PROMPT})

    def test_options_differ_as_their_settings_do(self):
        with tempfile.TemporaryDirectory() as td:
            report = self._bench(Path(td), FakeReader(DECOMPOSITIONS, ANSWERS), options=("v14", "v15"))
        tokens = lambda name: sum(r["tokens"] for r in report["per_question"][name].values())  # noqa: E731
        self.assertGreater(tokens("v15"), tokens("v14"))

    def test_the_first_option_can_be_held_to_a_versions_rows(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = run_cell(root / "cache", root / "cell.jsonl")
            target = root / "out" / "ours_dev" / "vX" / "hotpotqa_OURS_dev.jsonl"
            target.parent.mkdir(parents=True)
            target.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            report = self._bench(root, FakeReader(DECOMPOSITIONS, ANSWERS), options=("as_is",), check_rows="vX")
            rows[1]["metadata"]["packed_ids"] = list(reversed(rows[1]["metadata"]["packed_ids"]))
            target.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            other = self._bench(root, FakeReader(DECOMPOSITIONS, ANSWERS), options=("as_is",), check_rows="vX")
        self.assertEqual(report["same_evidence_as_rows"], {"version": "vX", "same": 2, "rows": 2})
        self.assertEqual(other["same_evidence_as_rows"], {"version": "vX", "same": 1, "rows": 2})

    def test_a_held_out_bench_refuses_the_banked_cache(self):
        with mock.patch.dict(os.environ, {"THESIS_CACHE_DIR": ""}), self.assertRaises(SystemExit) as caught:
            dev_ours.bench("hotpotqa", "a", ["v14"], Path("requirements.lock"))
        self.assertIn("development cache", str(caught.exception))

    def test_the_options_are_checked_at_the_door(self):
        argv = ["dev_ours", "bench", "--benchmark", "hotpotqa", "--options", "v14,nonsense"]
        with mock.patch("sys.argv", argv), self.assertRaises(SystemExit) as caught:
            dev_ours.main()
        self.assertIn("nonsense", str(caught.exception))


class TestBenchOnMultiHop(unittest.TestCase):
    """MultiHop has no held-out questions: the bench reads questions and metadata, never a label."""

    def _bench(self, root, warm=True, **kwargs):
        from src.retrievers.m4_raptor import RaptorSystem

        lock = root / "requirements.lock"
        lock.write_text("# lock\nnumpy==0.0.0\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"THESIS_OUTPUT_DIR": str(root / "out")}), \
                mock.patch("src.eval.multihop.MultiHopBenchmark", _NewsUnits), \
                mock.patch("scripts.pin_environment.check_lockfile", return_value=0), \
                mock.patch.object(RaptorSystem, "substrate_warm_path", return_value="warm" if warm else None), \
                ours_fakes(root / "cache", FakeReader({}, {})), \
                contextlib.redirect_stdout(io.StringIO()):
            return dev_ours.bench("multihop_rag", "a", ["v15", "v16"], lock, **kwargs)

    def test_it_reads_no_label_and_scores_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            report = self._bench(Path(td))
        self.assertEqual(len(report["per_question"]["v16"]), 6)

    def test_it_shows_what_the_focus_does(self):
        with tempfile.TemporaryDirectory() as td:
            report = self._bench(Path(td))
        before = report["summary"]["v15"]["means"]
        after = report["summary"]["v16"]["means"]
        self.assertEqual(after["names_a_source"], 1.0)
        self.assertEqual(after["every_source_read"], 1.0)
        self.assertGreaterEqual(after["from_named"], before["from_named"])
        self.assertGreater(after["from_named"], 0.8)

    def test_it_takes_a_seeded_sample(self):
        with tempfile.TemporaryDirectory() as td:
            first = self._bench(Path(td), limit=2)
        with tempfile.TemporaryDirectory() as td:
            second = self._bench(Path(td), limit=2)
        self.assertEqual(len(first["per_question"]["v16"]), 2)
        self.assertEqual(sorted(first["per_question"]["v16"]), sorted(second["per_question"]["v16"]))

    def test_it_never_builds_a_tree(self):
        with tempfile.TemporaryDirectory() as td, self.assertRaises(SystemExit) as caught:
            self._bench(Path(td), warm=False)
        self.assertIn("banked", str(caught.exception))

    def test_it_has_no_draws(self):
        with self.assertRaises(SystemExit) as caught:
            dev_ours.bench("multihop_rag", "b", ["v16"], Path("requirements.lock"))
        self.assertIn("no draws", str(caught.exception))

    def test_the_numbers_count_what_the_evidence_holds(self):
        index = SimpleNamespace(chunks=[SimpleNamespace(chunk_id=f"c{i}") for i in range(4)],
                                source=["A", "A", "B", "C"], date=["d1", "d2", "d3", "d4"])
        read = lambda *ids: [SimpleNamespace(chunk=SimpleNamespace(chunk_id=i)) for i in ids]  # noqa: E731
        prepared = SimpleNamespace(retrieved=read("c0", "c3"), extra={
            "ours_named_sources": ["A", "B"], "ours_named_dates": ["d1", "d3"], "ours_n_chunks_placed": 2})
        numbers = dev_ours._named_numbers(prepared, index)
        self.assertEqual(numbers["names_a_source"], 1.0)
        self.assertEqual(numbers["every_source_read"], 0.0)
        self.assertEqual(numbers["from_named"], 0.5)
        self.assertEqual(numbers["dated_read"], 0.5)
        self.assertEqual(numbers["placed"], 2.0)

    def test_a_question_naming_nothing_counts_for_nothing(self):
        index = SimpleNamespace(chunks=[SimpleNamespace(chunk_id="c0")], source=["A"], date=["d1"])
        prepared = SimpleNamespace(retrieved=[SimpleNamespace(chunk=SimpleNamespace(chunk_id="c0"))], extra={
            "ours_named_sources": [], "ours_named_dates": [], "ours_n_chunks_placed": 0})
        numbers = dev_ours._named_numbers(prepared, index)
        self.assertEqual(numbers["names_a_source"], 0.0)
        for name in ("every_source_read", "from_named", "dated_read"):
            self.assertIsNone(numbers[name])


class TestBestPhrase(unittest.TestCase):
    def test_the_gold_word_for_word(self):
        self.assertEqual(dev_ours.best_phrase_f1(["the Eighth Sphere"], "he rises to the eighth sphere and laughs"), 1.0)

    def test_nothing_of_it(self):
        self.assertEqual(dev_ours.best_phrase_f1(["a car"], "he rises to the eighth sphere"), 0.0)

    def test_part_of_it_and_the_better_gold(self):
        self.assertAlmostEqual(dev_ours.best_phrase_f1(["stolen money"], "he had some money"), 2 / 3)
        self.assertEqual(dev_ours.best_phrase_f1(["stolen money", "money"], "he had some money"), 1.0)


class TestDevRun(unittest.TestCase):
    """A development run logs its numbers and refuses the banked cache."""

    def test_refuses_without_a_development_cache(self):
        with mock.patch.dict(os.environ, {"THESIS_CACHE_DIR": ""}):
            with self.assertRaises(SystemExit):
                dev_ours.dev_run("hotpotqa", "v0", Path("requirements.lock"), False)

    def test_run_appends_one_log_line(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lock = root / "requirements.lock"
            lock.write_text("# lock\nnumpy==0.0.0\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"THESIS_CACHE_DIR": str(root / "cache"),
                                              "THESIS_OUTPUT_DIR": str(root / "out")}), \
                    mock.patch.dict(dev_ours.HELD_OUT, {"hotpotqa": TwoHotpotUnits}), \
                    mock.patch("scripts.pin_environment.check_lockfile", return_value=0), \
                    ours_fakes(root / "cache", FakeReader(DECOMPOSITIONS, ANSWERS)), \
                    contextlib.redirect_stdout(io.StringIO()):
                dev_ours.dev_run("hotpotqa", "v0", lock, False)
            log = (root / "out" / "ours_dev" / "DEV_LOG.jsonl").read_text().splitlines()
        self.assertEqual(len(log), 1)
        line = json.loads(log[0])
        self.assertEqual((line["version"], line["benchmark"], line["n_rows"]),
                         ("v0", "hotpotqa", 2))
        from ours.model import CODE_FINGERPRINT
        self.assertEqual(line["ours_code"], CODE_FINGERPRINT)

    def test_a_no_gold_run_keeps_its_rows_apart(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lock = root / "requirements.lock"
            lock.write_text("# lock\nnumpy==0.0.0\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"THESIS_CACHE_DIR": str(root / "cache"),
                                              "THESIS_OUTPUT_DIR": str(root / "out")}), \
                    mock.patch.dict(dev_ours.NO_GOLD, {"hotpotqa": _TwoUnitsNoGold}), \
                    mock.patch("scripts.pin_environment.check_lockfile", return_value=0), \
                    ours_fakes(root / "cache", FakeReader(DECOMPOSITIONS, ANSWERS)), \
                    contextlib.redirect_stdout(io.StringIO()):
                dev_ours.dev_run("hotpotqa", "v0", lock, False, no_gold=True)
            log = (root / "out" / "ours_dev" / "DEV_LOG.jsonl").read_text().splitlines()
            self.assertTrue((root / "out" / "ours_dev" / "v0_no_gold" / "hotpotqa_OURS_dev.jsonl").exists())
            self.assertFalse((root / "out" / "ours_dev" / "v0").exists())
            rows = dev_ours.read_rows(root / "out" / "ours_dev" / "v0_no_gold" / "hotpotqa_OURS_dev.jsonl")
        self.assertEqual(json.loads(log[0])["version"], "v0_no_gold")
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(float(row["retrieval"]["recall"]), 0.0, "gold reached the reader")

    def test_a_later_draw_keeps_its_rows_apart(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lock = root / "requirements.lock"
            lock.write_text("# lock\nnumpy==0.0.0\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"THESIS_CACHE_DIR": str(root / "cache"),
                                              "THESIS_OUTPUT_DIR": str(root / "out")}), \
                    mock.patch.dict(dev_ours.DRAWS["b"], {"hotpotqa": TwoHotpotUnits}), \
                    mock.patch("scripts.pin_environment.check_lockfile", return_value=0), \
                    ours_fakes(root / "cache", FakeReader(DECOMPOSITIONS, ANSWERS)), \
                    contextlib.redirect_stdout(io.StringIO()):
                dev_ours.dev_run("hotpotqa", "v0", lock, False, draw="b", local_dir=root / "vm")
            log = (root / "out" / "ours_dev" / "DEV_LOG.jsonl").read_text().splitlines()
            self.assertTrue((root / "out" / "ours_dev" / "v0_b" / "hotpotqa_OURS_dev.jsonl").exists())
            self.assertFalse((root / "out" / "ours_dev" / "v0").exists())
        self.assertEqual(json.loads(log[0])["version"], "v0_b")

    def test_no_gold_is_for_the_first_draw(self):
        with self.assertRaises(SystemExit) as caught:
            dev_ours.dev_run("hotpotqa", "v0", Path("requirements.lock"), False, no_gold=True, draw="b")
        self.assertIn("first draw", str(caught.exception))

    def test_rows_of_another_code_are_not_resumed_over(self):
        from ours.model import CODE_FINGERPRINT

        with tempfile.TemporaryDirectory() as td:
            cell = Path(td) / "cell.jsonl"
            dev_ours.refuse_other_code(cell, CODE_FINGERPRINT)
            cell.write_text(json.dumps({"metadata": {"ours_code": "something else"}}) + "\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as caught:
                dev_ours.refuse_other_code(cell, CODE_FINGERPRINT)
            self.assertIn("something else", str(caught.exception))
            cell.write_text(json.dumps({"metadata": {"ours_code": CODE_FINGERPRINT}}) + "\n", encoding="utf-8")
            dev_ours.refuse_other_code(cell, CODE_FINGERPRINT)
            cell.write_text('{"torn', encoding="utf-8")
            dev_ours.refuse_other_code(cell, CODE_FINGERPRINT)

    def test_the_draw_and_the_local_dir_reach_the_run(self):
        argv = ["dev_ours", "run", "--benchmark", "hotpotqa", "--version", "v0", "--draw", "b",
                "--local-dir", "/content/ours_local"]
        with mock.patch("sys.argv", argv), mock.patch.object(dev_ours, "dev_run") as run:
            dev_ours.main()
        self.assertEqual(run.call_args.kwargs["draw"], "b")
        self.assertEqual(run.call_args.kwargs["local_dir"], Path("/content/ours_local"))

    def test_the_flag_reaches_the_run(self):
        argv = ["dev_ours", "run", "--benchmark", "hotpotqa", "--version", "v0", "--no-gold"]
        with mock.patch("sys.argv", argv), mock.patch.object(dev_ours, "dev_run") as run:
            dev_ours.main()
        self.assertTrue(run.call_args.kwargs["no_gold"])


def _query(qid, text="Did A report X before B reported Y?", qtype="temporal_query"):
    return SimpleNamespace(query_id=qid, question_text=text, question_type=qtype)


def _long_reply(n_aspects=3, name_chars=100) -> str:
    """A well-formed multi-aspect reply longer than the scored cap, one character a token."""
    return json.dumps({"type": "multi_aspect", "aspects": [
        {"name": f"{i}" + "x" * name_chars, "importance": 0.3} for i in range(n_aspects)]})


class _CharReader:
    """One token per character, 0 as end of sequence; records each call."""

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def __call__(self):
        def generate_ids(system_prompt, user_prompt, max_new_tokens):
            self.calls.append((system_prompt, user_prompt, max_new_tokens))
            return ([ord(c) for c in self.replies.pop(0)] + [0])[:max_new_tokens]

        def decode(ids):
            return "".join(chr(i) for i in ids if i).strip()

        return generate_ids, decode, {0}


class _ReplayBench:
    def iter_eval_units(self, *, split):
        yield SimpleNamespace(queries=[_query("q1"), _query("q2", qtype="comparison_query")])


class TestDecomposeReplay(unittest.TestCase):
    """The replay names why a decomposition fails and reproduces the scored reply."""

    def test_failure_causes(self):
        ok = '{"type": "multi_aspect", "aspects": [{"name": "who", "importance": 0.5}]}'
        cases = {ok: None,
                 ok[:-1]: None,
                 'Here it is: {"type": "simple", "aspects": []} done': None,
                 "The question asks two things.": "no_json",
                 ok[:40]: "bad_json",
                 '[{"name": "who"}]': "not_object",
                 '{"type": "multi-aspect", "aspects": []}': "bad_type",
                 '{"type": "multi-aspect", "aspects": []': "bad_type",
                 '{"type": "multi_aspect", "aspects": [{"name": "who"}]}': "bad_aspects"}
        for reply, cause in cases.items():
            self.assertEqual(dev_ours.reply_failure(reply, "Who?"), cause, reply)

    def test_a_reply_cut_at_the_scored_cap(self):
        from ours import config as settings

        reader = _CharReader([_long_reply()])
        row = dev_ours.replay_row(_query("q1"), *reader(), cap=dev_ours.REPLAY_CAP,
                                  banked={"q1": True})
        self.assertGreater(len(_long_reply()), settings.DECOMPOSE_MAX_TOKENS)
        self.assertEqual(reader.calls, [(settings.DECOMPOSE_PROMPT,
                                         "Question: Did A report X before B reported Y?",
                                         dev_ours.REPLAY_CAP)])
        self.assertEqual((row["parse_failed"], row["failure"], row["cut"], row["ended"],
                          row["parses_with_room"], row["n_aspects"], row["banked_parse_failed"]),
                         (True, "bad_json", True, True, True, 1, True))
        self.assertEqual(len(row["reply"]), settings.DECOMPOSE_MAX_TOKENS)
        self.assertEqual(row["reply_full"], _long_reply())

    def test_a_reply_that_fits(self):
        reply = _long_reply(n_aspects=2, name_chars=5)
        row = dev_ours.replay_row(_query("q1"), *_CharReader([reply])(), cap=512, banked={})
        self.assertEqual((row["parse_failed"], row["failure"], row["cut"], row["n_aspects"],
                          row["reply"], row["reply_full"], row["banked_parse_failed"]),
                         (False, None, False, 2, reply, None, None))

    def test_a_reply_that_never_ends(self):
        row = dev_ours.replay_row(_query("q1"), *_CharReader(["{" * 600])(), cap=512,
                                  banked={})
        self.assertEqual((row["n_tokens"], row["ended"], row["cut"], row["parses_with_room"]),
                         (512, False, True, False))

    def test_summary_counts_causes_and_reproduction(self):
        reader = _CharReader([_long_reply(), _long_reply(2, 5), "No JSON here."])
        rows = [dev_ours.replay_row(_query(q, qtype=t), *reader(), cap=512,
                                    banked={"q1": True, "q2": True})
                for q, t in (("q1", "temporal_query"), ("q2", "temporal_query"),
                             ("q3", "comparison_query"))]
        s = dev_ours.replay_summary(rows)
        self.assertEqual((s["n"], s["n_parse_failed"], s["failure"], s["failed_and_cut"],
                          s["failed_but_parse_with_room"], s["never_ended"]),
                         (3, 2, {"bad_json": 1, "no_json": 1}, 1, 1, 0))
        self.assertEqual(s["failure_rate_by_type"],
                         {"comparison_query": 1.0, "temporal_query": 0.5})
        self.assertEqual(s["reproduction"], {"checked": 2, "mismatched": 1})

    def test_replay_writes_resumes_and_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lock = root / "requirements.lock"
            lock.write_text("# lock\nnumpy==0.0.0\n", encoding="utf-8")
            banked = root / "banked.jsonl"
            banked.write_text(json.dumps({"query_id": "q1",
                                          "metadata": {"ours_parse_failed": True}}) + "\n",
                              encoding="utf-8")
            out = root / "diag" / "multihop_rag_decompose.jsonl"

            def run(replies, resume):
                with mock.patch.dict("src.eval.runner.BENCHMARK_REGISTRY",
                                     {"multihop_rag": _ReplayBench}), \
                        mock.patch("scripts.pin_environment.check_lockfile", return_value=0), \
                        contextlib.redirect_stdout(io.StringIO()):
                    return dev_ours.replay("multihop_rag", lock, banked, out, resume,
                                           reader=_CharReader(replies))

            first = run([_long_reply(), _long_reply(2, 5)], resume=False)
            with self.assertRaises(SystemExit):
                run([], resume=False)
            # A dead session: q2's row half-written.
            lines = out.read_text(encoding="utf-8").splitlines(keepends=True)
            out.write_text(lines[0] + lines[1][:30], encoding="utf-8")
            second = run([_long_reply(2, 5)], resume=True)
            rows = dev_ours.read_rows(out)
            summary = json.loads(out.with_suffix(".summary.json").read_text(encoding="utf-8"))
        self.assertEqual([r["query_id"] for r in rows], ["q1", "q2"])
        self.assertEqual(first["reproduction"], {"checked": 1, "mismatched": 0})
        self.assertEqual(second, summary)
        self.assertEqual((summary["n"], summary["n_parse_failed"], summary["cap"]),
                         (2, 1, dev_ours.REPLAY_CAP))


if __name__ == "__main__":
    unittest.main()
