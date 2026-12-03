"""A reader call that runs out of GPU memory is retried with more room and nothing else changed.

NarrativeQA's test split holds movie scripts whose 200-word chunks run to ~1,000 tokens, so M2's
and M3's fifteen-chunk prompts reach ~20,000 tokens: more than the L4 holds beside the reader and
bge-m3, and the cell stopped with CUDA out of memory. Such a call is now retried, first with every
loaded embedder moved to the CPU for the call, then also with the KV cache offloaded. Both only
move tensors, so the call is the same call: the same prompt, the same decoding arguments, the same
reader. Every call that fits runs exactly once, as before; the embedders always come back; a call
too long for every step still stops the cell; the row of a retried call says how it was retried."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from src import models
from src.config import DEFAULT_CONFIG, GenerationConfig


class FakeOOM(RuntimeError):
    """Stands in for torch.OutOfMemoryError."""


def fake_torch(log):
    torch = types.ModuleType("torch")
    torch.OutOfMemoryError = FakeOOM
    torch.no_grad = contextlib.nullcontext
    torch.cuda = SimpleNamespace(OutOfMemoryError=FakeOOM, empty_cache=lambda: log.append("empty_cache"))
    return torch


class FakeEmbedder:
    def __init__(self, kind, log):
        self.device = SimpleNamespace(type=kind)
        self.log = log

    def to(self, device):
        kind = device if isinstance(device, str) else device.type
        self.log.append(("embedder_to", kind))
        self.device = SimpleNamespace(type=kind)
        return self


class Inputs(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return "PROMPT"

    def __call__(self, text, return_tensors=None):
        return Inputs(input_ids=np.zeros((1, 7), dtype=int))

    def decode(self, ids, skip_special_tokens=True):
        return "answer " + " ".join(str(int(i)) for i in ids)


class FakeReader:
    """Raises out-of-memory on its first `fail` calls; records each call's arguments and where
    the embedders were during it."""
    device = "cuda:0"

    def __init__(self, fail, embedders, refuse_offloaded=False):
        self.fail = fail
        self.embedders = embedders
        self.refuse_offloaded = refuse_offloaded
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append((kwargs, tuple(e.device.type for e in self.embedders)))
        if self.refuse_offloaded and kwargs.get("cache_implementation") == "offloaded":
            raise ValueError("Invalid `cache_implementation` (offloaded)")
        if self.fail:
            self.fail -= 1
            raise FakeOOM("CUDA out of memory. Tried to allocate 544.00 MiB")
        return np.array([[0] * 7 + [5, 6]])


class TestGenerateWithRoom(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.embedders = [FakeEmbedder("cuda", self.log)]
        self.retries = []
        loaded = weakref.WeakSet(self.embedders)
        for patch in (mock.patch.dict(sys.modules, {"torch": fake_torch(self.log)}),
                      mock.patch.object(models, "_LOADED_EMBEDDERS", loaded),
                      mock.patch.object(models, "GENERATE_RETRIES", self.retries)):
            patch.start()
            self.addCleanup(patch.stop)

    def _answer(self, reader):
        with mock.patch.object(models, "load_generator", lambda name: (FakeTokenizer(), reader)), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            text = models._generate_local("system", "user", GenerationConfig())
        return text, out.getvalue()

    def test_a_call_that_fits_runs_once_as_before(self):
        reader = FakeReader(0, self.embedders)
        text, printed = self._answer(reader)
        self.assertEqual(text, "answer 5 6")
        self.assertEqual(len(reader.calls), 1)
        self.assertNotIn("cache_implementation", reader.calls[0][0])
        self.assertEqual((self.log, self.retries, printed), ([], [], ""))

    def test_out_of_memory_retries_with_the_embedders_off_the_gpu(self):
        reader = FakeReader(1, self.embedders)
        text, printed = self._answer(reader)
        self.assertEqual(text, "answer 5 6")
        self.assertEqual([where for _, where in reader.calls], [("cuda",), ("cpu",)])
        # The same call: every argument of the first attempt, nothing added.
        self.assertEqual(reader.calls[1][0], reader.calls[0][0])
        self.assertEqual(self.embedders[0].device.type, "cuda")
        self.assertEqual(self.retries, [{"n_prompt_tokens": 7, "step": "embedders_off_gpu"}])
        self.assertIn("7-token prompt ran out of GPU memory", printed)
        self.assertLess(self.log.index(("embedder_to", "cpu")), self.log.index("empty_cache"))

    def test_still_short_then_the_kv_cache_is_offloaded_too(self):
        reader = FakeReader(2, self.embedders)
        text, _ = self._answer(reader)
        self.assertEqual(text, "answer 5 6")
        self.assertEqual([(kw.get("cache_implementation"), where) for kw, where in reader.calls],
                         [(None, ("cuda",)), (None, ("cpu",)), ("offloaded", ("cpu",))])
        first = dict(reader.calls[0][0])
        third = dict(reader.calls[2][0])
        third.pop("cache_implementation")
        self.assertEqual(third, first)
        self.assertEqual(self.embedders[0].device.type, "cuda")
        self.assertEqual(self.retries, [{"n_prompt_tokens": 7, "step": "kv_cache_offloaded"}])

    def test_too_long_for_every_step_stops_the_cell_with_the_embedders_back(self):
        reader = FakeReader(3, self.embedders)
        with self.assertRaisesRegex(RuntimeError, "does not fit on this GPU even with embedders_off_gpu and "
                                                  "kv_cache_offloaded"):
            self._answer(reader)
        self.assertEqual(len(reader.calls), 3)
        self.assertEqual(self.embedders[0].device.type, "cuda")
        self.assertEqual(self.retries, [])

    def test_a_transformers_that_refuses_the_offloaded_cache_says_so(self):
        reader = FakeReader(2, self.embedders, refuse_offloaded=True)
        with self.assertRaisesRegex(RuntimeError, "refuses the kv_cache_offloaded retry"):
            self._answer(reader)
        self.assertEqual(self.embedders[0].device.type, "cuda")
        self.assertEqual(self.retries, [])

    def test_an_embedder_already_on_the_cpu_is_left_where_it_is(self):
        cpu = FakeEmbedder("cpu", self.log)
        self.embedders.append(cpu)
        models._LOADED_EMBEDDERS.add(cpu)
        reader = FakeReader(1, self.embedders)
        self._answer(reader)
        self.assertEqual(self.log.count(("embedder_to", "cpu")), 1)
        self.assertEqual(self.log.count(("embedder_to", "cuda")), 1)
        self.assertEqual(cpu.device.type, "cpu")


class TestLoadEmbedder(unittest.TestCase):
    def test_every_loaded_embedder_is_known_and_held_weakly(self):
        fake = types.ModuleType("sentence_transformers")
        fake.SentenceTransformer = lambda name: FakeEmbedder("cuda", [])
        models.load_embedder.cache_clear()
        self.addCleanup(models.load_embedder.cache_clear)
        with mock.patch.dict(sys.modules, {"sentence_transformers": fake}), \
                mock.patch.object(models, "_LOADED_EMBEDDERS", weakref.WeakSet()):
            embedder = models.load_embedder("some/embedder")
            self.assertIn(embedder, models._LOADED_EMBEDDERS)
            self.assertIsInstance(models._LOADED_EMBEDDERS, weakref.WeakSet)


class TestRowSaysSo(unittest.TestCase):
    """Through the answer path and the runner's rows: a retried call's row names the step."""

    def test_the_retried_rows_metadata_names_the_step_the_others_have_nothing(self):
        from src.eval.base import BenchmarkRunner
        from src.retrievers.m2_flat_dense import FlatDenseSystem
        from tests.test_empty_corpus import fakes
        from tests.test_ours_smoke import TwoHotpotUnits

        calls = []

        def generate(system_prompt, user_prompt, cfg=None):
            calls.append(user_prompt)
            if len(calls) == 1:
                models.GENERATE_RETRIES.append({"n_prompt_tokens": 20000, "step": "embedders_off_gpu"})
            return "an answer"

        with tempfile.TemporaryDirectory() as td, fakes(Path(td) / "cache"), \
                mock.patch.object(models, "GENERATE_RETRIES", []), \
                mock.patch("src.models.generate", generate):
            out = Path(td) / "rows.jsonl"
            list(BenchmarkRunner(output_path=out, resume=False)
                 .run(FlatDenseSystem(config=DEFAULT_CONFIG), TwoHotpotUnits(), split="validation"))
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["metadata"].get("generate_retry"), "embedders_off_gpu")
        self.assertNotIn("generate_retry", rows[1]["metadata"])
        self.assertEqual([r["predicted_answer"] for r in rows], ["an answer", "an answer"])


if __name__ == "__main__":
    unittest.main()
