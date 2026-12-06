# Thesora — Final Project Report

**An evidence-grounded RAG research assistant.** Upload research papers (PDFs), ask questions, and get answers
that cite the exact sentence they came from. Every citation is checked against its passage. When the papers do
not contain the answer, Thesora says so instead of guessing, and shows the closest thing the papers do say.

Runs fully on one laptop: local Ollama model `qwen3:4b-instruct`, CPU only, no API keys, no cloud.
Stack: Python 3.11 · FastAPI · Streamlit · PyMuPDF · FAISS · BM25 · sentence-transformers.

---

## 1. Problem statement

Researchers increasingly use language models to read and compare papers. Plain models, and naive RAG systems
built on them, fail in three ways:

- **Hallucination.** They produce fluent claims and citations that the papers do not support.
- **Poor retrieval.** They miss exact technical terms, crowd out short papers, and lose answers split across
  two-column layouts.
- **False confidence.** They answer even when the papers are silent, so a researcher cannot tell a real
  answer from a guess.

Thesora retrieves precisely, makes the model answer only from retrieved passages, verifies every claim against
its cited passage, and refuses honestly when the evidence is missing. The user is never left with nothing:
they get the closest relevant sentence and questions the papers *can* answer.

---

## 2. Architecture

```
PDF ─► Clean extraction (PyMuPDF: headers/footers, stamps, front matter, references dropped; columns ordered)
    ─► Tables as their own passages ─► Chunks (512 chars, 100 overlap) + section & page metadata
    ─► Embeddings (all-MiniLM-L6-v2) ─► FAISS  +  BM25 keyword index
Question ─► (optional ✨ refine) ─► paper-scoped search if a paper is named
    ─► BM25 top 20 + dense top 20 ─► Reciprocal Rank Fusion (k = 60)
    ─► Cross-encoder rerank (ms-marco-MiniLM-L-6-v2), relevance floor 0.1, table slot for number questions
    ─► Context expansion (2 best passages + neighbours)
    ─► Abstain if best relevance < 0.35  (no model call)
    ─► Ollama qwen3:4b-instruct, answer with [n] citations
    ─► Verification: fuzzy + content recall + number guard + NLI meaning check
    ─► Self-repair (one stricter retry, unsupported claims removed)
    ─► FastAPI ─► Streamlit UI (answer card, citations, PDF page with highlighted sentence, Explain)
```

| Layer | Files |
|---|---|
| Ingestion | `app/ingestion/pdf_loader.py`, `clean_layout.py`, `layout.py` (tables, columns) |
| Retrieval | `app/retrieval/retriever.py`, `app/store/`, `app/embeddings/` |
| Generation & checks | `app/generation/verifier.py`, `trust.py` (metadata, evidence, NLI), `agree.py`, `viewer.py` (highlight, explain, glossary, suggestions), `prompt_refiner.py` |
| Pipelines | `app/pipelines/rag.py` (ask, compare, explain, suggest), `sessions.py` (isolated chats) |
| API | `app/api/main.py` |
| UI | `ui/streamlit_app.py`, `ui/styles.py`, `ui/page_viewer.py`, `ui/text_format.py` |
| Settings | `app/config.py` (every threshold can be changed with an environment variable) |

---

## 3. Features

### Phase 1: five core features
| # | Feature | What it does |
|---|---|---|
| F1 | Hybrid retrieval | BM25 + dense search fused with RRF: exact terms and reworded questions both work |
| F2 | Cross-encoder reranking | Re-scores candidates, keeps the best 5, drops passages below 0.1 relevance |
| F3 | Citation verification | Each `[n]` claim checked against passage *n*; every number must appear in it |
| F4 | Abstention + confidence | Refuses when nothing is relevant (no model call); confidence bar on every answer |
| F5 | Evaluation harness | Faithfulness, context precision/recall, relevancy, abstention, hit rate, retriever comparison |

**Extras:** Compare papers (table + research gaps), isolated chats, ✨ prompt refiner, research-grade UI.

### v2: thirteen new features
| # | Feature | Status |
|---|---|---|
| N1 | Tables become citable passages; two-column pages read column by column | ✅ |
| N2 | Search upgrades: context expansion on; contextual headers and multi-query available | ✅ / toggles |
| N3 | Comparison-table cells verified against each paper (✓ / ~ / ✗ / –) | ✅ |
| N4 | Real citation labels (Author et al., Year · page · section), BibTeX and notes export | ✅ |
| N5 | Per-sentence check and "silent papers" note | ✅ |
| N6 | Multi-part questions answered part by part | ✅ |
| N7 | Large files: 15 MB per PDF, 200 MB per chat, any number of files | ✅ |
| N8 | Meaning check (NLI, `nli-deberta-v3-xsmall`): entailed / weak / contradicted | ✅ on |
| N9 | PDF side panel: sharp zoomable page with the supporting sentence highlighted in yellow | ✅ |
| N10 | Self-repair: one stricter retry, unsupported claims removed | ✅ |
| N11 | 💡 Explain (plain English + Ask next follow-ups) and glossary of abbreviations | ✅ |
| N12 | Agree? mode: exact quotes per paper; number conflicts and true contradictions | ✅ |
| N13 | Stress test with noisy, look-alike and number-altered passages | ✅ |

### Final-version additions
- **Clean extraction:** only the paper's own content is indexed (1,037 instead of 1,243 passages on the
  six survey papers), and almost every passage can be highlighted on its page.
- **No dead ends.** A refusal shows "Closest thing your papers say (not an answer)", and ✨ Suggested
  questions only offers questions the papers can answer (relevance ≥ 0.5).
- **Paper-scoped search.** Questions that name a paper are searched inside that paper.
- **Redesigned interface.** Assistant answer cards, a quiet toolbar, a loading skeleton, a sticky message bar
  with a ✨ refine toggle, persistent Citation/Explain tabs, dark mode, and phone and tablet layouts.
- **Live workspace.** With papers loaded, the chat and a fixed side panel share the full window width. Each new
  answer opens its top source in the panel with the supporting sentence highlighted; a refusal keeps the last
  page. Questions, explanations, follow-ups and ✨ rewrites run in the background, so Open, Explain and the tabs
  keep working while the CPU answers. The Explain panel has the same ✨ / ➤ message bar as the chat. A round
  🌙 / ☀️ button switches the theme, an app-style logo replaces the plain title, and the "Press Enter" hints are gone.

---

## 4. Measured results

**Retrieval** on the six survey papers (20 questions: 10 exact-term, 10 reworded):

| Retriever | Hit rate | MRR | Exact-term | Reworded |
|---|---|---|---|---|
| Dense only (naive RAG) | 0.60 | 0.24 | 0.70 | 0.50 |
| BM25 only | 0.65 | 0.59 | 0.80 | 0.50 |
| Hybrid (RRF) | 0.70 | 0.53 | 0.80 | 0.60 |
| Hybrid + rerank + floor (v1) | 0.70 | 0.68 | 0.80 | 0.60 |
| **Thesora v2 (full)** | **0.85** | **0.78** | **0.90** | **0.80** |

**Answer quality** (v1, three sample papers): faithfulness 1.00, context precision 1.00, context recall 1.00,
answer relevancy 0.80, abstention accuracy 1.00, retrieval hit rate 1.00.

**Test papers:** `data/papers/Sample 1/` (six RAG-for-science papers) and `data/papers/Sample 2/` (six biomedical RAG papers).

**Biomedical check (Sample 2):** 23/23 questions retrieve the answer passage, Compare 6/6, all six paper labels correct, 899 of 902 passages highlightable on their page.

**Survey check:** 14/14 questions retrieve the answer passage, both out-of-scope questions are refused, and
Compare covers 6/6 papers.

**Meaning check (N8):**
- No correct answer was ever called contradicted (highest contradiction score 0.19 against a 0.5 threshold).
- None of 10 number-altered answers was accepted.
- About 35 ms per sentence on a CPU.

**Stress test (N13)**, measured with the real `qwen3:4b-instruct` on 3 questions per group. The model gets the
same evidence `ask()` gives it (paper-scoped search, best 2 passages, context expansion) plus the distractors:

| Group | Answered (not refused) | Citation recall | Citation precision | Distractor cited |
|---|---|---|---|---|
| Noisy (3 random passages added) | 3 / 3 | 1.00 | 0.67 | 0 / 3 |
| Look-alike (3 high-overlap passages added) | 3 / 3 | 1.00 | 0.67 | 0 / 3 |
| Counterfactual (numbers changed) | 2 / 3 | 1.00 | 0.00 | 0 / 3 |

In the counterfactual group the model repeated the changed numbers in 2 of 3 answers: it follows its sources, so a
wrong source gives a wrong number (a known limit, see section 7). An earlier version of this test gave the model
one raw 500-character passage, which often held only half the answer, so it refused 2 of 3 questions.

**Tests:** 117 automated tests (no Ollama or model downloads needed) and a 17-check backend script.

---

## 5. How to run (Windows, Git Bash)

One-time setup:
```bash
cd /c/dev && git clone https://github.com/Praveenraj2206/Thesora.git && cd Thesora
```
```bash
py -3.11 -m venv .venv && source .venv/Scripts/activate && pip install -r requirements.txt
```
```bash
ollama pull qwen3:4b-instruct
```
Check the install (expected: `Ran 117 tests ... OK`):
```bash
python -m unittest discover -s tests
```
Terminal 1 (backend; keep the Ollama app running):
```bash
cd /c/dev/Thesora && source .venv/Scripts/activate && uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```
Terminal 2 (interface, opens http://localhost:8501):
```bash
cd /c/dev/Thesora && source .venv/Scripts/activate && streamlit run ui/streamlit_app.py
```
Optional checks (terminal 2, backend running):
```bash
python scripts/verify_backend.py
```
```bash
python scripts/compare_retrievers.py
```
```bash
python scripts/evaluate.py
```
```bash
python scripts/sample2_check.py
```

---

## 6. Using Thesora

1. **Upload:** drop PDFs in the sidebar and press **Ingest papers**.
2. **Ask a question:** type in the message bar. Press **✨** to sharpen a rough question (press again to undo),
   then **➤** or Enter to send.
3. **Under each answer:**
   - **📚 Citations:** confidence, every passage with ✓/! status, the sentence and table checks.
   - **📄 Open source:** the page with the supporting sentence highlighted (zoomable).
   - **💡 Explain:** plain English plus *Ask next* questions.
   - **✨ Suggested questions:** what to ask next.
4. **Compare papers:** a side-by-side table with verified cells and research gaps.
5. **Agree?:** enter one topic. You get each paper's position quoted word for word, plus any number conflicts
   or contradictions.
6. **Sidebar:** your papers, the glossary, and **.bib** / **Notes** export. **+ New chat** starts an empty,
   isolated chat.

---

## 7. Known limits

- Scanned PDFs (no text layer) are rejected; OCR is not included.
- Some citations fail verification when distractors are mixed in (stress-test precision 0.67). A passage that is
  itself wrong is followed.
- Paper details (authors, year) are auto-detected and can be wrong. They can be corrected through the API.
- Very broad questions ("summarize every paper") may be refused in question mode; use Compare papers.
- Chats live in the backend's memory, so restarting the backend ends them (by design: nothing is saved to disk).
- The first question after starting the backend is about 17 s slower while the meaning-check model loads.

---

## 8. Team

| Contributor | Contribution |
|---|---|
| **Praveen Raj S** | Hybrid retrieval (F1), abstention + confidence (F4), prompt refiner; v2: N4, N5, N6, N7 |
| **ReddyMasi Manasa** | Reranking (F2), citation verification (F3), evaluation (F5); v2: N1, N2, N3, N8, N10, N12, N13 |
| **Pramod V** | Literature survey of 23 papers, research-gap analysis, v2 feature design, documentation |
| **E Akhila Reddy** | Tech stack, environment setup, architecture and system design |
| **Kushal U G** | User interface (themes, layout, PDF panel N9, Explain and glossary N11) and testing |
