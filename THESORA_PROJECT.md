# Thesora: Evidence-Grounded RAG Research Assistant

**Complete project documentation**

Repository: https://github.com/Praveenraj2206/Thesora

This document describes everything that was built in Thesora, how it works, how it was tested and what it
measured. Nothing is described here that is not in the code. Planned ideas that were *not* built are listed
separately in section 13 and are clearly marked.

---

## Contents

1. [Summary](#1-summary)
2. [The problem](#2-the-problem)
3. [What Thesora is](#3-what-thesora-is)
4. [Architecture](#4-architecture)
5. [Technology stack](#5-technology-stack)
6. [Features in detail](#6-features-in-detail)
7. [The user interface](#7-the-user-interface)
8. [Backend API](#8-backend-api)
9. [Evaluation and measured results](#9-evaluation-and-measured-results)
10. [Testing](#10-testing)
11. [Design decisions and trade-offs](#11-design-decisions-and-trade-offs)
12. [Known limitations](#12-known-limitations)
13. [Not built (possible future work)](#13-not-built-possible-future-work)
14. [How to install and run](#14-how-to-install-and-run)
15. [Project structure](#15-project-structure)
16. [Team](#16-team)
17. [Acknowledgements and licences](#17-acknowledgements-and-licences)
18. [Glossary](#18-glossary)

---

## 1. Summary

Thesora is a research assistant for scientific papers. A user uploads PDFs and asks questions. Thesora answers
**only from those papers**, puts a numbered citation on every claim, **checks every citation against the passage
it points to**, opens the cited page with the supporting sentence highlighted, and **refuses honestly** when the
papers do not contain the answer.

It runs entirely on one laptop: a local language model (`qwen3:4b-instruct` through Ollama) on the CPU, with no
API keys, no cloud services and nothing saved to disk.

Key numbers (details in section 9):

| Measure | Result |
|---|---|
| Retrieval hit rate, six survey papers (20 questions) | **0.85** for Thesora vs 0.60 for plain dense search (naive RAG) |
| Retrieval MRR, same test | **0.78** vs 0.24 |
| Retrieval checks, six survey papers | 14 / 14 |
| Retrieval checks, six biomedical papers (Sample 2) | 23 / 23 |
| Compare papers: papers covered | 6 / 6 on both paper sets |
| Answer quality (v1, three sample papers) | faithfulness 1.00, abstention accuracy 1.00 |
| Automated tests | 117 unit tests + 17-check backend script, all passing |

---

## 2. The problem

Researchers increasingly use large language models (LLMs) to read and compare papers. Plain chatbots, and
simple retrieval-augmented generation (RAG) systems built on them, fail in three ways:

1. **Hallucination.** They write fluent claims and citations that the papers do not support.
2. **Weak retrieval.** Pure embedding search misses exact technical terms ("omni-moderation-latest", "RRF-2"),
   lets long papers crowd out short ones, and loses answers that the PDF layout splits (two columns, tables,
   chunk boundaries).
3. **False confidence.** They answer even when the papers are silent, so a reader cannot tell a real answer from
   a guess.

Thesora was built to fix all three, on hardware a student has (a laptop CPU, no paid APIs).

---

## 3. What Thesora is

A **naive RAG** system embeds chunks, finds the most similar ones and lets the model write an answer. Thesora keeps
that idea but adds a check at every step:

| Step | Naive RAG | Thesora |
|---|---|---|
| Reading the PDF | Raw text, headers, footers and references included | Clean extraction: only the paper's own content, columns in reading order, tables as their own passages |
| Finding passages | Embedding similarity only | Keyword (BM25) + meaning (embeddings) search fused with RRF, cross-encoder reranking, relevance floor, paper-scoped search |
| Deciding to answer | Always answers | Refuses without calling the model when nothing relevant was found |
| Writing | Free text | Every sentence must cite numbered passages; the model may say `INSUFFICIENT_CONTEXT` |
| Checking | None | Every citation checked by wording, content words, numbers and meaning (NLI); failed claims get one repair attempt, then are removed |
| Showing evidence | A file name, at best | Author-year label, page and section; the page itself with the supporting sentence highlighted |

Three modes are available in the interface:

- **Ask a question**: a cited, verified answer.
- **Compare papers**: a table with one row per paper plus a Research Gaps section.
- **Agree?**: each paper's position on one topic, quoted word for word, with number conflicts and contradictions
  flagged.

---

## 4. Architecture

### 4.1 Components

```
┌──────────────────────────── Streamlit UI (ui/) ────────────────────────────┐
│ sidebar: upload, papers, glossary, export │ chat column │ side panel (PDF, │
│                                            │             │ Explain)         │
└──────────────────────────────┬─────────────────────────────────────────────┘
                               │ HTTP (JSON), one session id per chat
┌──────────────────────────────▼─────────────── FastAPI (app/api/main.py) ───┐
│ sessions · ingest · ask · synthesize · agree · refine · explain · suggest  │
│ highlight · page images · PDF · metadata · BibTeX · notes export · health  │
└──────────────────────────────┬─────────────────────────────────────────────┘
                               │ one ResearchAssistant per chat (in memory)
┌──────────────────────────────▼──────────── app/pipelines/rag.py ───────────┐
│ ingestion → index → retrieval → abstention → generation → verification    │
└───┬──────────────┬──────────────┬───────────────┬──────────────────────────┘
    │              │              │               │
 PyMuPDF      FAISS + BM25    cross-encoders   Ollama (qwen3:4b-instruct)
 (PDF text,   (MiniLM          (reranker,       local LLM on the CPU
 tables,      embeddings)      NLI checker)
 page images)
```

### 4.2 What happens when a PDF is uploaded

1. **Validation** (`app/api/main.py`): must start with `%PDF`, at most 15 MB per file and 200 MB per chat.
   Scanned PDFs without a text layer are rejected with a clear message.
2. **Clean extraction** (`app/ingestion/clean_layout.py`, `pdf_loader.py`): running headers and footers, page
   numbers, the sideways arXiv stamp, the page-1 author/affiliation block, e-mail and URL footnotes, tiny figure
   labels, superscript citation markers and the reference list are removed. Two-column pages are read column by
   column. Word spaces lost in tightly justified text are rebuilt from the gaps between letters.
3. **Tables** (`app/ingestion/layout.py`): each detected table becomes its own passage in markdown rows, headed by
   its "Table N: …" caption.
4. **Chunking** (`app/ingestion/chunker.py`): 512-character chunks with 100 characters of overlap; each keeps its
   page number and section heading.
5. **Metadata** (`app/generation/trust.py`): title, authors, year and DOI are read from page 1, so sources can be
   labelled "Xiong et al., 2024 · p.6 · Results".
6. **Paper names**: the title's short name, the first author and system names the paper itself repeats
   ("PaperQA2", "LitQA2") are recorded, so questions naming a paper can be searched inside it.
7. **Glossary** (scispaCy's Schwartz–Hearst abbreviation detector): "RCS = reranking and contextual summarization".
8. **Indexing**: embeddings (`all-MiniLM-L6-v2`, 384 dimensions) go into FAISS; the same text goes into a BM25
   keyword index.

### 4.3 What happens when a question is asked

1. **Multi-part check**: a question with several parts is split and each part is answered separately (no model
   call needed to split).
2. **Retrieval**: BM25 top 20 + dense top 20 → Reciprocal Rank Fusion (k = 60) → 8 candidates. If the question
   names a paper, the search runs inside that paper with a wider pool. Abbreviations are spelled out for the
   reranker.
3. **Reranking**: a cross-encoder (`ms-marco-MiniLM-L-6-v2`) scores each candidate against the question; the best
   5 are kept and anything below 0.1 relevance is dropped. For number questions the best relevant table keeps the
   last slot.
4. **Abstention**: if the best relevance is below **0.35**, Thesora refuses immediately, **without calling the
   model**.
5. **Context expansion**: the 2 best passages are sent together with their neighbouring passage, so an answer cut
   at a chunk boundary is not lost.
6. **Generation**: the local model answers with `[n]` citations or replies `INSUFFICIENT_CONTEXT` (which becomes a
   refusal).
7. **Verification**: each cited sentence is checked against its passage (wording, content words, numbers) and by
   the NLI meaning check.
8. **Self-repair**: if any sentence fails, the model gets one stricter retry; sentences still unsupported are
   removed and the answer says how many claims were removed. If nothing true is left, Thesora refuses.
9. **Confidence**: 0.5 × relevance of the top 3 passages + 0.3 × share of verified citations + 0.2 × share of
   claims covered by citations.
10. **Display**: the answer card, citation badges, the side panel opening the top source with the supporting
    sentence highlighted.

---

## 5. Technology stack

| Part | Choice | Why |
|---|---|---|
| Language | Python 3.11 | Ecosystem for ML and PDFs |
| Backend | FastAPI + Uvicorn | Typed JSON API, file uploads, automatic docs at `/docs` |
| Interface | Streamlit (1.35 or newer) | Fast to build a full web UI in Python |
| PDF processing | PyMuPDF | Text with positions and fonts (for cleaning, columns, tables), page images, highlights |
| Chunking | LangChain text splitters | Reliable recursive splitting |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` | Small, fast on CPU |
| Vector search | FAISS (CPU) | Fast in-memory similarity search |
| Keyword search | rank_bm25 | Exact technical terms |
| Reranker | cross-encoder `ms-marco-MiniLM-L-6-v2` | Much better ordering than embedding similarity |
| Meaning check | cross-encoder `nli-deberta-v3-xsmall` (283 MB) | Entailment / contradiction per claim, about 35 ms per sentence on CPU |
| Fuzzy matching | RapidFuzz | Citation verification |
| Abbreviations | scispaCy detector via `unv-scispacy-abbr`, blank spaCy pipeline | Glossary without downloading a language model |
| Language model | Ollama + `qwen3:4b-instruct` (about 2.5 GB) | Runs locally on a CPU; the instruct (non-thinking) version does not leak reasoning text |
| PDF viewer (optional mode) | streamlit-pdf-viewer | pdf.js view of the cited page |

---

## 6. Features in detail

Features are grouped as they were developed: five core features (F1–F5), extras, thirteen v2 features (N1–N13),
then the final-version additions. Every threshold mentioned below is a setting in `app/config.py` that can be
changed with an environment variable of the same name.

### 6.1 Core features (Phase 1)

**F1 · Hybrid retrieval** (`app/retrieval/retriever.py`)
Keyword search (BM25, top 20) and meaning search (MiniLM embeddings in FAISS, top 20) run side by side and are
merged with Reciprocal Rank Fusion (k = 60) into 8 candidates. Exact terms such as "omni-moderation-latest" and
reworded questions both find the right passage.

**F2 · Cross-encoder reranking** (`app/retrieval/retriever.py`)
The cross-encoder reads the question and each candidate together and scores relevance from 0 to 1. The best 5 are
kept; anything below 0.1 is dropped so irrelevant text never reaches the model. On the survey papers the floor
removes about 25% of passages (an average of 3.8 instead of 5) without losing any answer passage.

**F3 · Citation verification** (`app/generation/verifier.py`)
Every sentence with a `[n]` marker is compared with passage *n*. It is verified when the fuzzy partial match
reaches 75/100 **or** at least 70% of its content words are in the passage, **and** every number in the claim
appears in the passage (number guard). A sentence citing `[1][2]` may pass against both passages together. The
cited paper's own name and reporting words ("reports", "according to") are not required to appear. Each source is
shown as ✓ Verified or ! Unverified.

**F4 · Abstention and confidence** (`app/pipelines/rag.py`)
If the best passage scores below 0.35, Thesora answers "The documents don't contain enough information to answer
this question." without calling the model. It also refuses when the model replies `INSUFFICIENT_CONTEXT`. Every
answer carries a confidence score (see 4.3, step 9), shown as a green / amber / red bar (green from 0.7, amber
from 0.4).

**F5 · Evaluation harness** (`scripts/evaluate.py`, `scripts/compare_retrievers.py`)
`evaluate.py` runs the golden question set (`data/eval/golden_qa.json`: 10 answerable questions and 2 that must be
refused) and measures faithfulness (graded by the local model), context precision, context recall, answer
relevancy, abstention rate and accuracy, and retrieval hit rate. `compare_retrievers.py` compares dense-only,
BM25-only, hybrid, hybrid + rerank, hybrid + rerank + floor and the full v2 pipeline on 20 questions (10 exact-term,
10 reworded).

### 6.2 Extras

- **Compare papers (cross-paper synthesis).** Each paper is searched separately (up to 3 passages per paper,
  24 in total) and passages are picked round-robin, so every paper gets a row even when one paper is much longer.
  The model writes a table (`| Paper | Approach / Method | Key Results |`) and a **Research Gaps** section listing
  limitations the papers themselves state, all with citations.
- **Isolated chats.** Each chat has its own in-memory index and only sees its own PDFs. Refreshing the page or
  pressing **New chat** starts an empty chat. PDFs are never written to disk; idle chats expire after 120 minutes;
  at most 20 chats are kept.
- **Prompt refiner ✨** (`app/generation/prompt_refiner.py`, rules adapted from prompt-master). Rewrites a rough
  question ("deepera reranking how good") into a precise one that retrieves better. Pressing ✨ again restores the
  original text. Nothing is sent until the user presses ➤ or Enter. In Compare mode it refines a topic instead.
- **Research-grade interface.** Light "paper" theme and dark theme, answer cards, citation badges, a compact
  citations pop-up and the confidence meter (section 7).

### 6.3 Version 2: thirteen features

**N1 · Tables and two-column pages.** Tables become citable passages (`chunk_type="table"`) with page and section.
Two-column pages are read column by column. Setting: `PDF_LAYOUT_MODE=auto` (`plain` = text only).

**N2 · Search upgrades.** Three options were built and measured:
- (a) *Contextual headers* ("Title › Section" added to the search text): **off by default**, because it measured
  worse for hybrid search (hit rate 0.80 → 0.70). `CONTEXT_HEADERS=1` turns it on.
- (b) *Multi-query*: one short model call writes 2 rewordings and results are merged. **Off by default** (extra model
  call). `MULTI_QUERY=1`.
- (c) *Context expansion*: **on**. The 2 best passages are sent with their next (or previous) passage, and
  verification uses the same text. Limiting it to the top 2 adds 58% context instead of 116%.

**N3 · Comparison-table cells verified.** Each Compare cell is split into claims and checked against that paper's
own passages: ✓ Supported, ~ Partly supported, ✗ Not found in text, – Not stated, with the evidence page
(**Table check** in the citations pop-up).

**N4 · Real citation labels and export.** Title, authors, year and DOI are detected at upload (marked
auto-detected; affiliation symbols like ♣ † ‡ are stripped; ALL-CAPS two-line titles are joined). Sources read
"Author et al., Year · page · section". The sidebar exports **.bib** (BibTeX) and **Notes (.md)** containing only
verified citations. Metadata can be corrected through the API (`PATCH …/metadata`); there is no edit form in the UI.

**N5 · Per-sentence check and silent papers.** Every answer sentence is labelled ✓ Verified, ~ Weak, ! Unverified
or ○ Uncited (**Sentence check**). A footer names papers that had nothing relevant: "No evidence from: Paper X —
silence is not disagreement".

**N6 · Partial answers.** Questions with several parts (split on `?`, `;`, "as well as", "and also"; each part at
least 4 words) are answered part by part; a part the papers cannot answer shows "Not found in your papers" while
the other parts are still answered. Part chips show which part was answered.

**N7 · Large files.** Up to 15 MB per PDF, a warning above 5 MB, at most 200 MB per chat, any number of files.
A file over the limit fails on its own while the others are still read.

**N8 · Meaning check (NLI).** A local NLI model checks whether the passage really *means* what the claim says:
entailed / weak / contradicted. A contradiction (probability ≥ 0.5) always fails the sentence. On by default
(`NLI_ENABLED=0` turns it off). The model loads with the first question after starting the backend (about 17 s once).

**N9 · PDF side panel with highlight.** The cited page is shown as a sharp image (rendered at 216 dpi) with the
sentence that supports the answer highlighted in yellow, not the whole passage. Pinch or Ctrl + scroll zooms, drag
moves, and −, +, **Fit** and **Go to highlight** buttons are provided. Pages are served from memory.
`PDF_PANEL_MODE=viewer` switches to a pdf.js viewer, `image` to a plain image.

**N10 · Self-repair.** If any sentence fails verification, the model gets exactly one stricter retry ("use only the
passages, keep a citation on every sentence, omit anything unsupported"). Sentences still unsupported are removed
and the answer notes "N claims removed because they could not be verified". If nothing remains, Thesora refuses.

**N11 · Explain and glossary.** **💡 Explain** gives a short plain-English explanation of an answer or a passage,
using only that answer's passages, labelled "Plain-English explanation — not evidence", plus three **Ask next**
questions. Clicking one answers it through the normal cited pipeline. Abbreviation long forms found in the papers
are shown under the explanation and in the sidebar **Glossary** (most used first, one entry per term per chat,
"LLMs" counted as "LLM"); long forms are also added to keyword search.

**N12 · Agree? mode.** For one topic, each paper's position is the sentence the cross-encoder scores highest for
that topic, quoted word for word (no model call), with page and section. A paper is quoted only if that sentence
scores at least 0.3. Conflicts are graded by severity:
- ⚠️ *Numbers differ* (severity 2): the same metric with different values. Citation numbers such as "[8, 9]" and
  author-year references are ignored so they are not mistaken for results.
- ⚠️ *Contradiction* (severity 3, uses N8): only when two quotes share at least 30% of their key words and the NLI
  model is at least 0.8 sure in both directions.
- ~ *Wording differs* (severity 1): not a disagreement; listed only when the user switches it on.
If only one paper discusses the topic, Thesora says so instead of reporting "no conflicts".

**N13 · Stress test** (`scripts/stress_eval.py`, metrics from ALCE). The model is given the true evidence plus
(a) 3 random passages from other papers, (b) 3 look-alike passages with high word overlap, or (c) the true evidence
with its numbers changed. It measures citation recall and precision, how often a distractor is cited or ranked
first, and how often changed numbers are repeated.

### 6.4 Final-version additions

- **Clean extraction** (described in 4.2): on the six survey papers it leaves 1,037 passages instead of 1,243, and
  almost every passage can be found and highlighted on its page (899 of 902 text passages in the biomedical set).
- **Paper-scoped search.** A question that names a paper ("Which embedding model does Almanac use?") is searched
  inside that paper. Only real names count: the title's short name, the first author, or a system name the paper
  uses at least twice as often as any other paper. Shared terms such as "PubMed" never scope a question.
- **No dead ends.** After a refusal, Thesora shows "Closest thing your papers say (not an answer)" with the nearest
  related sentence and its source (only if it is at least loosely related). A refused follow-up offers **Try
  instead** questions. **✨ Suggested questions** under an answer offers three questions; the model writes six and
  only those whose best passage scores at least 0.5 are shown, so suggestions get answered rather than refused.
- **Live workspace** (section 7): a constant side panel that follows the answers, background processing so the page
  stays usable while the CPU works, the same ✨ / ➤ message bar in the Explain panel, a round theme button and an
  app-style logo.

---

## 7. The user interface

### 7.1 Layout

| Area | What it contains |
|---|---|
| **Sidebar** (left) | Thesora logo and model status ("Ready · qwen3:4b-instruct"), **＋ New chat**, the **Library** uploader (drag PDFs, **Ingest papers**), this chat's papers with pages and passages, the **Glossary**, **.bib** and **Notes** export |
| **Header** | "Ask your papers", the paper count, the round 🌙 / ☀️ theme button (top right) |
| **Mode bar** (pinned) | Ask a question · Compare papers · Agree? |
| **Chat column** | Questions, answer cards, the loading card, the message bar pinned at the bottom |
| **Side panel** (right) | **Citation** tab (the page with the highlight) and **Explain** tab |

With papers loaded the page uses the full window width (chat and panel about 7 : 5), so the PDF page is large.

### 7.2 Answer card

Each answer shows the text with numbered citation badges (hover one to see its paper and page), the time taken,
small notes (part chips, "N claims removed", silent papers) and one row of actions:

- **📚 Citations (n)**: a pop-up with the confidence bar and every retrieved passage: label, ✓ / ! status,
  relevance score, a preview with the supporting sentence marked, and its own **📄 Open** and **💡 Explain**. The
  **Sentence check** and (for comparisons) **Table check** are at the bottom.
- **📄 Open source**: opens the top source in the side panel.
- **💡 Explain**: explanation and Ask next questions in the Explain tab.
- **✨ Suggested questions**: three answerable next questions; one click asks it.

### 7.3 The side panel follows the conversation

- Each new answer **automatically opens its top source** in the Citation tab, scrolled to the highlighted
  sentence. Compare opens the first paper's best passage; Agree? opens the first paper's quoted position.
- A refused (zero-confidence) answer **keeps the last page** in place.
- **📄 Open** on any passage shows that passage instead.
- The Explain tab has an **Ask your own follow-up** bar that works like the main one.
- Both tabs keep their content when switching.

### 7.4 Background processing

Questions, explanations, follow-ups and ✨ rewrites run in background threads. A small card shows what Thesora is
doing and the seconds elapsed ("Retrieving, reranking and verifying… 12s"). Meanwhile the page stays usable: Open,
Explain, tabs and earlier answers still respond. A new question can be sent once the current answer is ready; if
one is sent too early, the user is told and the text stays in the box. Because one local model answers one
request at a time, an explanation requested during an answer finishes after that answer.

### 7.5 Message bar

One line: text box, **✨** (rewrite; press again to restore the original) and **➤** (send; Enter also sends). The
✨ button is disabled while a rewrite runs, and a small "Rewriting your question… Ns" counter is shown. No "Press
Enter" hints are shown. If the user edits the text while a rewrite runs, the rewrite is not applied over it.

### 7.6 Themes and screen sizes

- Light theme (warm "paper" colours) and dark theme, switched by one round 🌙 / ☀️ button. The choice is kept in the
  address (`?theme=dark`), so it survives a refresh; `UI_DEFAULT_THEME=dark` makes dark the default. Hover hints
  and the PDF panel's zoom controls follow the theme.
- Tablet and phone layouts: the panel stacks under the chat, answer actions wrap as whole buttons, the message bar
  and the theme button stay in place, and the page never scrolls sideways (checked at 1920, 1440, 900 and 390 px).

### 7.7 Screenshots

| | |
|---|---|
| ![Home](docs/screenshots/01-home.png) Start screen | ![Answer](docs/screenshots/02-answer-with-source.png) Answer with its source opened and highlighted |
| ![Citations](docs/screenshots/03-citations.png) Citations pop-up | ![Explain](docs/screenshots/04-explain.png) Explain panel |
| ![Refusal](docs/screenshots/05-refusal.png) Honest refusal | ![Compare](docs/screenshots/06-compare.png) Compare papers |
| ![Agree](docs/screenshots/07-agree.png) Agree? mode | ![Dark](docs/screenshots/08-dark.png) Dark theme |

![Phone](docs/screenshots/09-phone.png)

---

## 8. Backend API

All chat endpoints are under `/sessions/{id}`; each chat is isolated. Interactive documentation is served at
`http://127.0.0.1:8000/docs` while the backend runs.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status, Ollama reachability and model, limits, number of live chats |
| `POST /sessions` | Start a new empty chat |
| `GET /sessions/{id}` · `DELETE /sessions/{id}` | Chat details · end the chat and forget its PDFs |
| `POST /sessions/{id}/ingest` | Upload PDFs (multipart field `files`); per-file ingested / skipped / failed |
| `GET /sessions/{id}/documents` | Papers in the chat |
| `POST /sessions/{id}/ask` | Cited, verified answer with sources, confidence, sentence report, repair info, parts |
| `POST /sessions/{id}/synthesize` | Comparison table, research gaps and table-cell checks |
| `POST /sessions/{id}/agree` | Per-paper positions and graded conflicts for a topic |
| `POST /sessions/{id}/refine` | Sharper question or topic with a one-line reason |
| `POST /sessions/{id}/explain` | Plain-English explanation, glossary terms and follow-up questions |
| `POST /sessions/{id}/suggest` | Answerable next questions |
| `POST /sessions/{id}/highlight` | Where the supporting sentence is on a page (for the highlight) |
| `GET /sessions/{id}/documents/{doc}/pdf` · `/page/{n}.png` | The PDF · one page as an image |
| `GET /sessions/{id}/metadata` · `PATCH …/documents/{doc}/metadata` | Read · correct title, authors, year, DOI |
| `GET /sessions/{id}/bibtex` · `GET /sessions/{id}/export` | BibTeX · notes in markdown |
| `GET /sessions/{id}/glossary` | Abbreviations found in the papers |

Errors are JSON `{"detail": "..."}` with a readable message: 400 bad input, 404 chat ended, 413 file too large,
422 unreadable PDF, 502 bad model reply, 503 Ollama down or model missing.

---

## 9. Evaluation and measured results

### 9.1 Test papers

| Set | Papers |
|---|---|
| Survey papers (`data/papers/`, also `Sample 1/`) | Ai2 Scholar QA, DeepEra, HySemRAG, Agentic Hybrid RAG, OpenScholar, PaperQA |
| Biomedical papers (`data/papers/Sample 2/`) | Almanac, BioRAG, Clinfo.ai, MedRAG, PaperQA2, Self-BioRAG |

### 9.2 Retrieval comparison (`compare_retrievers.py`, six survey papers, 20 questions)

A hit means the passage holding the answer is among the 5 passages the model sees.

| Retriever | Hit rate | MRR | Exact-term hit | Reworded hit |
|---|---|---|---|---|
| Dense only (naive RAG) | 0.60 | 0.24 | 0.70 | 0.50 |
| BM25 only | 0.65 | 0.59 | 0.80 | 0.50 |
| Hybrid (RRF) | 0.70 | 0.53 | 0.80 | 0.60 |
| Hybrid + rerank | 0.70 | 0.68 | 0.80 | 0.60 |
| Hybrid + rerank + floor (v1) | 0.70 | 0.68 | 0.80 | 0.60 |
| **Thesora v2 (full)** | **0.85** | **0.78** | **0.90** | **0.80** |

Hybrid search fixes exact terms, reranking fixes ordering (MRR 0.53 → 0.68), and v2 (paper-scoped search,
abbreviation spell-out, table slot, context expansion) lifts both hit rate and MRR.

### 9.3 Retrieval checks without the language model

| Script | Result |
|---|---|
| `survey_check.py` (six survey papers) | 14 / 14 questions retrieve the answer passage; both out-of-scope questions are refused; Compare covers 6 / 6 papers |
| `sample2_check.py` (six biomedical papers) | 23 / 23 checks (exact terms, reworded questions, numbers, tables, abbreviations, refusals); Compare covers 6 / 6 papers; correct author-year labels for all six papers |

### 9.4 Answer quality (`evaluate.py`, v1, three earlier sample papers)

| Faithfulness | Context precision | Context recall | Answer relevancy | Abstention accuracy | Retrieval hit rate |
|---|---|---|---|---|---|
| 1.00 | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 |

A quick run on the survey papers (`--limit 3 --no-judge`) answered all answerable questions (abstention rate 0.0).

### 9.5 Meaning check (N8) calibration

- No correct golden answer was ever labelled contradicted (highest contradiction score 0.19 against the 0.5 threshold).
- None of 10 answers with altered numbers was accepted (6 caught as contradictions, 4 as weak).
- About 35 ms per sentence on a CPU.

### 9.6 Stress test (N13), real `qwen3:4b-instruct`, 3 questions per group

The model gets the same evidence `ask()` would give it (paper-scoped search, best 2 passages, context expansion)
plus the distractors. Two runs (one on the development machine, one on a Windows laptop) gave:

| Group | Refused | Citation recall | Citation precision | Distractor cited |
|---|---|---|---|---|
| Noisy (3 random passages added) | 0 / 3 | 1.00 | 0.67 | 0 / 3 |
| Look-alike (3 high-overlap passages added) | 0 / 3 | 1.00 | 0.60–0.67 | 0 / 3 |
| Counterfactual (numbers changed) | 1 / 3 | 1.00 | 0.00 | – |

In the counterfactual group the model repeated the changed numbers in 2 of 3 answers: it follows its sources, so a
wrong source produces a wrong number. Thesora cannot know that a paper is wrong (see section 12).

### 9.7 Speed (laptop CPU)

An answer typically takes about 20–80 seconds with `qwen3:4b-instruct`, depending on the machine and answer
length; a refusal for an off-topic question is almost instant because the model is not called. Ingesting the six
biomedical papers took about 5 minutes on a Windows laptop (embeddings, tables, glossary). The first question after
starting the backend takes about 17 s longer while the meaning-check model loads.

---

## 10. Testing

### 10.1 Unit tests: 117, no Ollama or model downloads needed

```bash
python -m unittest discover -s tests
```

| File | Tests | Covers |
|---|---|---|
| `test_core.py` | 27 | RRF, relevance floor, citation verification, abstention, confidence, the ask pipeline, Ollama client errors, text clean-up and headings, evaluation helpers |
| `test_survey_fixes.py` | 23 | Glued words, metadata, paper names, scoped search, Compare coverage, verifier exceptions |
| `test_clean_layout.py` | 18 | Header/footer, stamp, author-block, footnote and reference removal; column order |
| `test_api.py` | 12 | Sessions, isolation, upload limits, error codes |
| `test_refiner.py` | 9 | Prompt refiner output and fallbacks |
| `test_trust.py` | 8 | Sentence statuses, NLI contradiction override, removing unsupported sentences, silent papers, table-cell checks, metadata / BibTeX / notes, question splitting |
| `test_v2_rest.py` | 8 | Tables as passages, two-column report, Agree? positions and conflict severities, stress-test number changes, multi-query fallback |
| `test_viewer.py` | 7 | Highlight matching, explain, glossary, suggestions |
| `test_sample2_fixes.py` | 5 | Biomedical-paper fixes (affiliation marks, ALL-CAPS titles, shared terms, citation numbers in Agree?) |

### 10.2 Backend check: 17 checks (`scripts/verify_backend.py`, backend running)

F1 fusion against an independent RRF computation; F2 reranker ordering and score range; F3 a faithful claim
verifies and a fabricated claim is flagged; N10 self-repair removes the fabricated claim; F4 off-topic refusal
without a model call, on-topic answer with confidence, `INSUFFICIENT_CONTEXT` handling; F5 `evaluate.py` writes
results; and seven API checks (health, upload of 6 PDFs, chat isolation, refusal, real answer, comparison, refine,
chat deletion). Expected: `PASS=17 FAIL=0`.

### 10.3 Other scripts

`check_extraction.py` (columns, tables and what cleaning dropped), `survey_check.py`, `sample2_check.py`,
`compare_retrievers.py`, `evaluate.py`, `stress_eval.py`.

### 10.4 Interface testing

The interface was tested in a real browser (Playwright, Chromium) against the real model: upload, ask, automatic
source opening, a refusal keeping the last page, clicking Explain and Open while an answer runs, the Explain
follow-up bar (✨ rewrite, ✨ restore, ➤ send), the theme button, and widths of 1920, 1440, 900 and 390 px in light
and dark, with no page errors. A step-by-step manual checklist on the biomedical papers was also run.

---

## 11. Design decisions and trade-offs

- **Local model, CPU only.** Privacy and zero cost over speed. A 4-billion-parameter instruct model is the largest
  that answers in reasonable time on a laptop CPU; its weaker writing is compensated by verification and repair.
- **Refuse before calling the model.** The 0.35 relevance threshold saves time and prevents the model from
  improvising when nothing relevant exists.
- **Verify, then repair, then remove.** Showing fewer, verified claims is preferred over showing more, unverified
  ones. The repair is limited to one retry to keep latency bounded.
- **Measured before turning features on.** Contextual headers were built but left off because they lowered hybrid
  hit rate; multi-query is off because it costs an extra model call; context expansion is limited to the top 2
  passages to keep prompts short.
- **Agree? without a model.** Positions are exact quotes chosen by the reranker, so they cannot be hallucinated;
  contradictions need strict two-way NLI agreement to avoid false alarms.
- **Nothing on disk.** Chats live in memory and expire; this keeps uploaded papers private but means a backend
  restart ends all chats.
- **Streamlit for the UI.** Fast to build; background threads and auto-refreshing fragments were used so the page
  stays responsive during long CPU work.

---

## 12. Known limitations

- Scanned PDFs (images without a text layer) are rejected; OCR is not included.
- Answers are slow on a CPU (about 20–80 s); one local model handles one request at a time.
- A passage that is itself wrong is followed (stress test: changed numbers repeated in 2 of 3 answers).
- With distractor passages mixed in, some citations fail verification (stress-test citation precision 0.60–0.67).
- Questions sharing no key terms with the papers can be refused even when the answer exists; ✨ refine (or
  `MULTI_QUERY=1`) usually helps.
- Very broad questions ("summarize every paper") may be refused in question mode; Compare papers is the right mode.
- Paper details (authors, year) are detected automatically and can be wrong; they can be corrected through the API
  only.
- If the reranker cannot load, relevance falls back to embedding similarity, for which the 0.35 threshold was not
  tuned.
- Restarting the backend ends every chat.
- Explain works on an answer or a passage; selecting text with the mouse inside the PDF is not supported.

---

## 13. Not built (possible future work)

These were **not** implemented; they are listed only as ideas:

- OCR for scanned PDFs.
- Saving chats or libraries between sessions (user accounts, a database).
- Streaming the answer word by word.
- A GPU or hosted-model option for faster answers.
- Editing paper metadata from the interface (currently API only).
- Selecting text in the PDF to explain it.
- Figure and image understanding (figures are skipped, only their captions and text are used).

---

## 14. How to install and run

Windows with Git Bash (the commands are the same on macOS/Linux, with `source .venv/bin/activate`).

**One-time setup** (needs Python 3.11, Git and the Ollama app):

```bash
mkdir -p /c/dev && cd /c/dev && git clone https://github.com/Praveenraj2206/Thesora.git && cd Thesora
```
```bash
py -3.11 -m venv .venv && source .venv/Scripts/activate && pip install --timeout 120 --retries 10 -r requirements.txt
```
```bash
ollama pull qwen3:4b-instruct
```
```bash
python -m unittest discover -s tests
```
Expected: `Ran 117 tests ... OK`. Keep the project outside OneDrive (sync can break the virtual environment).

**Start** (keep the Ollama app running):

Terminal 1, backend:
```bash
cd /c/dev/Thesora && source .venv/Scripts/activate && uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```
Terminal 2, interface (opens http://localhost:8501):
```bash
cd /c/dev/Thesora && source .venv/Scripts/activate && streamlit run ui/streamlit_app.py
```

**Use:** upload PDFs in the sidebar and press **Ingest papers**, then ask in the message bar. Example questions
with expected answers are in the README ("Try it with the sample papers").

**Optional checks** (terminal 3, backend running):
```bash
python scripts/verify_backend.py
```
```bash
python scripts/sample2_check.py
```
```bash
python scripts/compare_retrievers.py
```
```bash
python scripts/evaluate.py --limit 3 --no-judge
```
```bash
python scripts/stress_eval.py --limit 3
```

---

## 15. Project structure

```
app/
  api/main.py                FastAPI endpoints, upload validation, readable errors
  config.py                  every setting (each overridable by an environment variable)
  core/                      data classes and error types
  embeddings/embedder.py     MiniLM embeddings
  ingestion/pdf_loader.py    PDF text with sections and pages
  ingestion/clean_layout.py  header/footer/stamp/author/footnote/reference removal, column order
  ingestion/layout.py        tables as passages, column detection
  ingestion/chunker.py       512-character chunks with 100 overlap
  retrieval/retriever.py     BM25 + dense + RRF, cross-encoder rerank, floor, table slot
  store/vector_store.py      in-memory FAISS store
  generation/llm.py          Ollama client and prompts
  generation/verifier.py     citation verification (F3)
  generation/trust.py        metadata, paper names, sentence report, NLI, self-repair, evidence sentences
  generation/agree.py        Agree? positions and conflicts (N12)
  generation/viewer.py       highlight, explain, glossary, suggestions
  generation/prompt_refiner.py  ✨ refiner
  pipelines/rag.py           ask, compare, agree, explain, suggest (the whole pipeline)
  pipelines/sessions.py      isolated in-memory chats with expiry
ui/
  streamlit_app.py           the interface
  styles.py                  light and dark themes, layout CSS
  page_viewer.py             zoomable page with highlight
  text_format.py             answer and table formatting
scripts/                     evaluation, retrieval comparison, checks, stress test
tests/                       117 unit tests
data/papers/                 sample papers (survey set, Sample 1, Sample 2)
data/eval/                   golden questions, stress cases, results
docs/screenshots/            interface screenshots
```

---

## 16. Team

| Contributor | Contribution |
|---|---|
| **Praveen Raj S** | Hybrid retrieval (F1); abstention + confidence (F4); prompt refiner; v2: citation labels with BibTeX and notes export (N4), per-sentence check and silent papers (N5), partial answers (N6), large-file handling (N7) |
| **ReddyMasi Manasa** | Cross-encoder reranking (F2); citation verification (F3); evaluation harness (F5); v2: PDF tables (N1), search upgrades (N2), table-cell verification (N3), meaning check (N8), self-repair (N10), Agree? contradiction finder (N12), stress-test evaluation (N13) |
| **Pramod V** | Literature survey of 23 papers, research-gap analysis, v2 feature design, README and reports |
| **E Akhila Reddy** | Tech-stack identification, environment setup, architecture and system design |
| **Kushal U G** | User interface (themes, layout, PDF side panel N9, Explain panel and glossary N11) and testing (unit tests, backend checks, browser tests) |

---

## 17. Acknowledgements and licences

| Project | How Thesora uses it | Licence |
|---|---|---|
| prompt-master | Rules adapted for the prompt refiner | MIT |
| PyMuPDF | PDF text, layout, tables, highlights and page images | AGPL-3.0 |
| streamlit-pdf-viewer | Optional pdf.js panel mode | see repository |
| scispaCy (via unv-scispacy-abbr) and spaCy | Abbreviation glossary | Apache-2.0 / MIT |
| sentence-transformers | Embeddings, reranker, NLI | Apache-2.0 |
| FAISS | Vector search | MIT |
| rank_bm25 | Keyword search | Apache-2.0 |
| RapidFuzz | Citation verification | MIT |
| LangChain text splitters | Chunking | MIT |
| Ollama + Qwen3 | Local language model | MIT / Apache-2.0 |
| FastAPI, Streamlit | Backend and interface | MIT / Apache-2.0 |
| PaperQA2 | Idea only: grading contradictions by severity | Apache-2.0 |
| ALCE | Idea only: citation recall and precision metrics | MIT |
| RAG_Techniques | Idea only: contextual chunk headers; no code copied | see repository |

---

## 18. Glossary

| Term | Meaning |
|---|---|
| RAG | Retrieval-augmented generation: find relevant text first, then let a language model answer from it |
| Chunk / passage | A short piece of a paper (here 512 characters) that is searched and cited |
| BM25 | A classic keyword-ranking formula; good at exact terms |
| Embedding / dense search | Text turned into a vector so passages with similar meaning are found |
| FAISS | A library for fast vector search |
| RRF | Reciprocal Rank Fusion: merges ranked lists by summing 1 / (k + rank), k = 60 |
| Cross-encoder | A model that reads question and passage together and scores relevance (or entailment) |
| Relevance floor | Passages scoring below 0.1 are dropped |
| Abstention | Refusing to answer when the evidence is missing |
| NLI | Natural language inference: does passage A entail, contradict or neither, statement B |
| Hit rate / MRR | Share of questions whose answer passage is retrieved / average of 1 ÷ rank of that passage |
| Faithfulness | Whether the answer is supported by the retrieved passages |
| Citation recall / precision | Share of claims that carry a citation / share of citations whose passage supports the claim |
| Self-repair | One stricter retry for unsupported sentences, then removal |
| Ollama | Software that runs language models locally |
