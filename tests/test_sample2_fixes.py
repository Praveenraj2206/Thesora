"""Fixes found by testing the biomedical papers (data/papers/Sample 2): author marks, ALL-CAPS titles,
shared terms that are not paper names, and citations in Agree? number conflicts. No Ollama needed."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("NLI_ENABLED", "0")

import fitz  # noqa: E402

from app.generation.agree import numbers_with_context  # noqa: E402
from app.generation.trust import extract_metadata, paper_names  # noqa: E402


def _first_page(lines: list[tuple[str, float, float]]) -> Path:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    for text, y, size in lines:
        page.insert_text((72, y), text, fontsize=size)
    path = Path(tempfile.mkdtemp()) / "paper.pdf"
    doc.save(str(path))
    return path


class MetadataTests(unittest.TestCase):
    def test_authors_with_symbol_marks_are_found(self):
        path = _first_page([("Benchmarking Retrieval-Augmented Generation for Medicine", 80, 14),
                            ("Guangzhi Xiong♣†, Qiao Jin♡†, Zhiyong Lu♡§", 112, 11),
                            ("Abstract", 200, 11)])
        self.assertEqual(extract_metadata(path, "MedRAG.pdf")["authors"][:2], ["Guangzhi Xiong", "Qiao Jin"])

    def test_all_caps_title_continues_on_a_smaller_line(self):
        path = _first_page([("LANGUAGE AGENTS ACHIEVE SUPERHUMAN SYNTHESIS OF", 98, 17),
                            ("SCIENTIFIC KNOWLEDGE", 120, 13.8),
                            ("Michael D. Skarlinski", 166, 10), ("Abstract", 260, 10)])
        meta = extract_metadata(path, "PaperQA2.pdf")
        self.assertTrue(meta["title"].endswith("SCIENTIFIC KNOWLEDGE"))
        self.assertEqual(meta["authors"][0], "Michael D. Skarlinski")


class PaperNameTests(unittest.TestCase):
    def test_hyphenated_system_name_stays_whole(self):
        pages = [SimpleNamespace(text="Self-BioRAG retrieves. " * 6)]
        self.assertIn("Self-BioRAG", paper_names({}, pages))

    def test_term_shared_by_papers_does_not_scope_a_question(self):
        from app.pipelines.rag import ResearchAssistant

        a = ResearchAssistant.__new__(ResearchAssistant)
        chunk = lambda d, t: SimpleNamespace(doc_id=d, chunk_type="text", text=t)  # noqa: E731
        a.store = SimpleNamespace(_chunks=[chunk("clinfo", "PubMed PubMed PubMed PubMedRS"),
                                           chunk("medrag", "PubMed PubMed MIRAGE MIRAGE MIRAGE")])
        a.paper_names = {"clinfo": {"PubMed": 9, "Lozano": 500}, "medrag": {"MIRAGE": 9}}
        self.assertEqual(a._scope("How big is the PubMed corpus?")[0], None)  # shared term: search everything
        self.assertEqual(a._scope("How many questions does MIRAGE contain?")[0], {"medrag"})


class AgreeCitationTests(unittest.TestCase):
    def test_citation_years_and_reference_numbers_are_not_results(self):
        self.assertEqual(numbers_with_context("LLMs hallucinate (Singhal et al., 2023a; Nori et al., 2023a) [8, 9]."), {})
        self.assertEqual(numbers_with_context("Liu et al. (2023) report 91 percent accuracy.")["accuracy"], {"91"})


if __name__ == "__main__":
    unittest.main()
