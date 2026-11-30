"""The baselines on the full round (M1-M4, as preregistered, their own prompt): the runner's own
command per cell, rows on the VM's disk with Drive copies, the matrix's readers at the matrix's
revisions, a cache of their own; an M4 cell resumed after a session ended has the tree of the
unit it was interrupted on cleared first, as the README prescribes, and nothing else."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts import full_baselines as fb
from src.retrievers.m4_raptor import M4_SUBSTRATE_NAMESPACE
from tests.test_ours_smoke import ANSWERS, DECOMPOSITIONS, FakeReader, TwoHotpotUnits, ours_fakes

LLAMA, QWEN = "meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-7B-Instruct"


class TestRegistry(unittest.TestCase):
    def test_one_bank_per_reader_at_the_matrixs_revisions(self):
        self.assertEqual(fb.BANKS, {"p11_full": LLAMA, "p10_full": QWEN})
        # MATRIX.csv's generator_revision for every banked cell of each column.
        self.assertEqual(fb.MATRIX_REVISIONS, {LLAMA: "0e9e39f249a16976918f6564b8830bc894c89659",
                                               QWEN: "a09a35458c702b33eeacc393d103063234e8bc28"})
        self.assertEqual(fb.SYSTEMS, ("M1", "M2", "M3", "M4"))
        self.assertEqual(fb.BASELINE_CACHE, "cache_baselines_full")


class TestCell(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.bank = self.root / "drive" / "p11_full"
        self.local = self.root / "local"
        self.cache = self.root / "cache_baselines_full"
        self.commands, self.cleared = [], []
        self.patch = mock.patch("src.paths.cache_dir", lambda: self.cache)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.td.cleanup()

    def _runner(self, system="M2", benchmark="hotpotqa_full"):
        def run(command, cwd):
            self.commands.append(command)
            out = Path(command[command.index("--output") + 1])
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"query_id": "q0", "system_id": system, "benchmark": benchmark}) + "\n")
            out.with_suffix(".summary.json").write_text("{}", encoding="utf-8")
            return SimpleNamespace(returncode=0)
        return run

    def _cell(self, system="M2", benchmark="hotpotqa_full", bank=None, hub=lambda g: None):
        with contextlib.redirect_stdout(io.StringIO()):
            fb.cell(system, benchmark, bank or self.bank, self.local, run=self._runner(system, benchmark),
                    check_hub=hub, clear=lambda *a: self.cleared.append(a))

    def test_the_runners_own_command_with_the_banks_reader(self):
        self._cell("M3", "narrativeqa_test")
        command = self.commands[0]
        self.assertEqual(command[command.index("-m") + 1], "src.eval.runner")
        self.assertEqual(command[command.index("--system") + 1], "M3")
        self.assertEqual(command[command.index("--benchmark") + 1], "narrativeqa_test")
        self.assertEqual(command[command.index("--split") + 1], "test")
        self.assertEqual(command[command.index("--generator") + 1], LLAMA)
        self.assertEqual(command[-1], "--resume")
        self.assertEqual(Path(command[command.index("--output") + 1]),
                         self.local / "p11_full" / "narrativeqa_test_M3_test.jsonl")
        self.assertEqual(sorted(p.name for p in self.bank.iterdir()),
                         ["narrativeqa_test_M3_test.jsonl", "narrativeqa_test_M3_test.summary.json"])

    def test_the_qwen_bank_runs_qwen(self):
        self._cell("M1", "hotpotqa_full", bank=self.root / "drive" / "p10_full")
        command = self.commands[0]
        self.assertEqual(command[command.index("--generator") + 1], QWEN)
        self.assertEqual(command[command.index("--split") + 1], "validation")

    def test_a_finished_cell_is_not_run_again(self):
        self._cell()
        self._cell()
        self.assertEqual(len(self.commands), 1)

    def test_only_m4_has_its_interrupted_tree_cleared(self):
        self._cell("M2")
        self.assertEqual(self.cleared, [])
        self._cell("M4", "narrativeqa_test")
        self.assertEqual(len(self.cleared), 1)
        self.assertEqual(self.cleared[0][:2], ("narrativeqa_test", LLAMA))

    def test_refusals_before_any_work(self):
        for kwargs, message in (({"benchmark": "hotpotqa"}, "the full round's benchmarks"),
                                ({"system": "OURS"}, "M1, M2, M3, M4"),
                                ({"bank": self.root / "drive" / "p11"}, "p11_full or p10_full")):
            with self.assertRaisesRegex(SystemExit, message):
                self._cell(**kwargs)
        with mock.patch("src.paths.cache_dir", lambda: self.root / "cache_ours_full"):
            with self.assertRaisesRegex(SystemExit, "cache_baselines_full"):
                self._cell()

        def moved(generator):
            raise SystemExit(f"[baselines] REFUSED: {generator} moved")
        with self.assertRaisesRegex(SystemExit, "moved"):
            self._cell(hub=moved)
        self.assertEqual(self.commands, [])

    def test_rows_of_another_cell_are_never_resumed_over(self):
        rows = self.local / "p11_full" / "hotpotqa_full_M2_validation.jsonl"
        rows.parent.mkdir(parents=True)
        rows.write_text(json.dumps({"query_id": "q0", "system_id": "M3", "benchmark": "hotpotqa_full"}) + "\n",
                        encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "rows of M3"):
            self._cell("M2", "hotpotqa_full")
        self.assertEqual(self.commands, [])


class TestHubRevision(unittest.TestCase):
    def test_the_hub_must_serve_the_matrixs_revision(self):
        api = mock.Mock()
        api.model_info.return_value = SimpleNamespace(sha="0e9e39f249a16976918f6564b8830bc894c89659")
        with mock.patch("huggingface_hub.HfApi", return_value=api):
            fb.check_revision(LLAMA)
            api.model_info.return_value = SimpleNamespace(sha="0" * 40)
            with self.assertRaisesRegex(SystemExit, "the matrix ran"):
                fb.check_revision(LLAMA)


class TestInterruptedTree(unittest.TestCase):
    """M4's tree of a unit with questions still to answer is cleared; finished units' are kept."""

    def _setup(self, cache):
        from src.eval.runner import SYSTEM_REGISTRY

        units = TwoHotpotUnits().units
        m4 = SYSTEM_REGISTRY["M4"](config=fb.runner_config(LLAMA))
        for unit in units:
            m4.index_items(unit.corpus)
        return units, m4

    def test_the_interrupted_units_tree_goes_the_finished_ones_stays(self):
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td) / "cache_baselines_full"
            with ours_fakes(cache, FakeReader(DECOMPOSITIONS, ANSWERS)), \
                    mock.patch.dict("src.eval.runner.BENCHMARK_REGISTRY", {"hotpotqa_full": TwoHotpotUnits}):
                units, m4 = self._setup(cache)
                rows = Path(td) / "rows.jsonl"
                # Unit 0's question answered; unit 1's not, though its tree was flushed.
                rows.write_text(json.dumps({"query_id": units[0].queries[0].query_id}) + "\n", encoding="utf-8")
                kept = m4.substrate_warm_path(units[0].corpus)
                gone = m4.substrate_warm_path(units[1].corpus)
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    cleared = fb.clear_interrupted("hotpotqa_full", LLAMA, rows)
                self.assertEqual(cleared, [gone])
                self.assertFalse(Path(gone).exists())
                self.assertTrue(Path(kept).exists())
                self.assertIn("cleared", out.getvalue())
                # Nothing left to clear on the next pass.
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(fb.clear_interrupted("hotpotqa_full", LLAMA, rows), [])

    def test_no_rows_yet_clears_a_first_unit_flushed_before_its_answer(self):
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td) / "cache_baselines_full"
            with ours_fakes(cache, FakeReader(DECOMPOSITIONS, ANSWERS)), \
                    mock.patch.dict("src.eval.runner.BENCHMARK_REGISTRY", {"hotpotqa_full": TwoHotpotUnits}):
                units, m4 = self._setup(cache)
                with contextlib.redirect_stdout(io.StringIO()):
                    cleared = fb.clear_interrupted("hotpotqa_full", LLAMA, Path(td) / "absent.jsonl")
                self.assertEqual(len(cleared), 2)
                self.assertEqual(list((cache / M4_SUBSTRATE_NAMESPACE).rglob("manifest.json")), [])

    def test_only_inside_the_baselines_cache(self):
        with tempfile.TemporaryDirectory() as td:
            with ours_fakes(Path(td) / "cache", FakeReader(DECOMPOSITIONS, ANSWERS)):
                with self.assertRaisesRegex(SystemExit, "cache_baselines_full"):
                    fb.clear_interrupted("hotpotqa_full", LLAMA, Path(td) / "rows.jsonl")


class TestCli(unittest.TestCase):
    def test_cell_takes_system_benchmark_bank(self):
        seen = []
        with mock.patch.object(fb, "cell", lambda *a, **k: seen.append(a)), \
                mock.patch.object(sys, "argv", ["full_baselines", "cell", "--system", "M4", "--benchmark",
                                                "narrativeqa_test", "--bank", "x/p11_full", "--local-dir", "y"]):
            fb.main()
        self.assertEqual(seen[0][:2], ("M4", "narrativeqa_test"))
        self.assertEqual((Path(seen[0][2]).name, Path(seen[0][3]).name), ("p11_full", "y"))


if __name__ == "__main__":
    unittest.main()
