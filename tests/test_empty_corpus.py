"""A corpus the baselines' own document filter leaves empty (every document under
min_chars_per_doc = 200): HotpotQA's full dev set holds such units, which the registered 1,000
never did. M2, M3 and M4 raised "No chunks produced" there and stopped the cell. They now index
nothing: retrieve() returns nothing, the reader answers from the system's own prompt with an empty
evidence block, the row says so (empty_corpus), and the next unit indexes as before. A corpus
with any document over the filter is untouched."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.config import DEFAULT_CONFIG
from src.eval.types import ANSWER_TYPE_FREE_FORM, CorpusItem, EvalQuery, EvalUnit, GoldAnswer
from src.retrievers.m2_flat_dense import FlatDenseSystem
from src.retrievers.m3_hybrid import HybridRRFSystem
from src.retrievers.m4_raptor import RaptorSystem
from tests.test_ours_smoke import ANSWERS, DECOMPOSITIONS, FakeReader, fake_embed, hotpot_unit, ours_fakes


def short_unit(k: int = 9) -> EvalUnit:
    """Ten titled paragraphs, each one sentence well under 200 characters."""
    items = []
    for j in range(10):
        title = f"Band{k}x{j}"
        items.append(CorpusItem(item_id=f"{title}::sent0", parent_id=title, span_id="sent0",
                                text=f"{title} is a band.", metadata={"title": title, "sent_id": 0}))
    query = EvalQuery(query_id=f"short{k}", question_text=f"Which band is Band{k}x0?", parent_scope=None,
                      gold_answers=(GoldAnswer(answer_type=ANSWER_TYPE_FREE_FORM, free_form="a band"),),
                      gold_passage_sets=(frozenset({(f"Band{k}x0", "sent0")}),), question_type="comparison")
    return EvalUnit(corpus_id=f"hotpot::short{k}", corpus=tuple(items), queries=(query,))


@contextlib.contextmanager
def fakes(cache):
    reader = FakeReader(DECOMPOSITIONS, dict(ANSWERS))
    replies = []

    def generate(system_prompt, user_prompt, cfg=None):
        replies.append((system_prompt, user_prompt))
        return "a band"
    with ours_fakes(cache, reader), \
            mock.patch("src.retrievers.m2_flat_dense.embed_texts", fake_embed), \
            mock.patch("src.retrievers.m3_hybrid.embed_texts", fake_embed), \
            mock.patch("src.models.generate", generate), \
            contextlib.redirect_stdout(io.StringIO()):
        yield replies


SYSTEMS = (FlatDenseSystem, HybridRRFSystem, RaptorSystem)


class TestEmptyCorpus(unittest.TestCase):
    def test_each_baseline_indexes_nothing_and_answers_with_no_evidence(self):
        for cls in SYSTEMS:
            with self.subTest(cls.__name__), tempfile.TemporaryDirectory() as td, fakes(Path(td)) as replies:
                system = cls(config=DEFAULT_CONFIG)
                system.index_items(short_unit().corpus)
                self.assertEqual(system.chunks, [])
                self.assertEqual(system.retrieve("Which band is Band9x0?"), [])
                result = system.answer("Which band is Band9x0?")
                self.assertEqual((result.answer, result.retrieved, result.packed, result.evidence_tokens),
                                 ("a band", [], [], 0))
                self.assertIs(result.extra.get("empty_corpus"), True)
                # The system's own prompt, with an empty evidence block.
                self.assertEqual(replies[-1][1], "Evidence:\n\n\nQuestion: Which band is Band9x0?")

    def test_the_next_unit_indexes_as_before(self):
        for cls in SYSTEMS:
            with self.subTest(cls.__name__), tempfile.TemporaryDirectory() as td, fakes(Path(td)):
                system = cls(config=DEFAULT_CONFIG)
                system.index_items(short_unit().corpus)
                system.index_items(hotpot_unit(0).corpus)
                self.assertTrue(system.chunks)
                self.assertTrue(system.retrieve("Where did topic0x0 travel with topic0x1?"))
                self.assertNotIn("empty_corpus", system.answer("Where did topic0x0 travel with topic0x1?").extra)

    def test_a_normal_unit_is_untouched(self):
        for cls in SYSTEMS:
            with self.subTest(cls.__name__), tempfile.TemporaryDirectory() as td, fakes(Path(td)):
                system = cls(config=DEFAULT_CONFIG)
                system.index_items(hotpot_unit(0).corpus)
                self.assertFalse(system._empty_corpus)
                self.assertNotIn("empty_corpus", system.answer("Where did topic0x0 travel with topic0x1?").extra)

    def test_m4_caches_nothing_for_it_and_stays_cold(self):
        with tempfile.TemporaryDirectory() as td, fakes(Path(td)):
            m4 = RaptorSystem(config=DEFAULT_CONFIG)
            m4.index_items(short_unit().corpus)
            self.assertFalse(m4.tree_cache_hit)
            self.assertIsNone(m4.substrate_warm_path(short_unit().corpus))
            self.assertEqual(list(Path(td).rglob("manifest.json")), [])


class TestRunnerRow(unittest.TestCase):
    """Through the runner's loop: the empty unit gets its row, the cell goes on."""

    def test_m4_row_for_the_empty_unit_then_the_next(self):
        from src.eval.base import BenchmarkRunner
        from tests.test_ours_smoke import TwoHotpotUnits

        class Units(TwoHotpotUnits):
            def __init__(self):
                super().__init__()
                self.units = [short_unit(), hotpot_unit(0)]

        with tempfile.TemporaryDirectory() as td, fakes(Path(td) / "cache"):
            out = Path(td) / "rows.jsonl"
            list(BenchmarkRunner(output_path=out, resume=False, require_cold_tree=True)
                 .run(RaptorSystem(config=DEFAULT_CONFIG), Units(), split="validation"))
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["query_id"] for r in rows], ["short9", "q0"])
        self.assertEqual((rows[0]["n_retrieved"], rows[0]["metadata"].get("empty_corpus")), (0, True))
        self.assertEqual(rows[0]["retrieval"]["f1"], 0.0)
        self.assertGreater(rows[1]["n_retrieved"], 0)
        self.assertNotIn("empty_corpus", rows[1]["metadata"])


if __name__ == "__main__":
    unittest.main()
