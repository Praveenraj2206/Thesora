# Thesora: feature checks (Sample 2 — biomedical RAG papers)

Every expected answer below was checked against the PDFs in `data/papers/Sample 2/`. If an answer says
something the **Pass** column doesn't, open the cited page before calling it a pass. The same checks on the
survey papers (`Sample 1`) are in the README table *Try it with the sample papers*.

| File | Paper | Label Thesora shows |
|---|---|---|
| `Almanac.pdf` | Almanac: retrieval-augmented LMs for clinical medicine | Zakka et al., 2023 |
| `BioRAG.pdf` | BioRAG: a RAG-LLM framework for biological question reasoning | Wang et al., 2024 |
| `CLINFO AI.pdf` | Clinfo.ai: open-source retrieval-augmented LLM for medical questions | Lozano et al., 2023 |
| `MedRAG.pdf` | Benchmarking RAG for medicine (MIRAGE / MedRAG) | Xiong et al., 2024 |
| `PaperQA2.pdf` | Language agents achieve superhuman synthesis of scientific knowledge | Skarlinski et al., 2024 |
| `Self-BioRAG.pdf` | Improving medical reasoning through retrieval and self-reflection | Jeong et al., 2024 |

---

## Part 0 · Start

Terminal 1 (keep the Ollama app running):
```bash
cd /c/dev/Thesora && source .venv/Scripts/activate && uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```
Terminal 2:
```bash
cd /c/dev/Thesora && source .venv/Scripts/activate && streamlit run ui/streamlit_app.py
```
In the browser: **＋ New chat** → **Upload** → select all 6 PDFs in `data/papers/Sample 2` → **Ingest papers**.

**Pass:** "6 papers indexed · about 930 passages"; the top chip reads *6 papers · … passages*; **In this chat**
lists the six papers with pages and passages. The first question takes ~17 s longer (meaning-check model loads once).

---

## Part A · Visible features (step by step)

### A1 · Ask a question: hybrid retrieval (F1)
| # | Ask | Pass looks like |
|---|---|---|
| 1 | `What does RRF-2 combine in MedRAG?` | **BM25 and MedCPT** (RRF-4 fuses all four retrievers). Exact rare term → keyword half. Cites Xiong et al., 2024. |
| 2 | `Which public API did Clinfo.ai use to fetch PubMed abstracts?` | **NCBI Entrez (E-utilities)**. Reworded question → meaning half. Cites Lozano et al., 2023. |
| 3 | `How many questions does MIRAGE contain?` | **7,663 questions from five medical QA datasets**. |

### A2 · Reranking: the right paper first (F2)
| # | Ask | Pass looks like |
|---|---|---|
| 4 | `Which embedding model does Almanac use?` | **text-embedding-ada-002** (OpenAI, 1,536 dimensions). Citation [1] is Almanac — not Self-BioRAG or MedRAG, which use **MedCPT**. |
| 5 | `Which retriever does Self-BioRAG use?` | **MedCPT** (off-the-shelf biomedical retriever). Cites Jeong et al., 2024 — not BioRAG (the names are similar on purpose). |

### A3 · Citations and numbers (F3) — the 📚 Citations pop-up
| # | Ask | Pass looks like |
|---|---|---|
| 6 | `How much does MedRAG improve accuracy over chain-of-thought prompting?` | **1% to 18% relative** (up to 18%); GPT-3.5 and Mixtral reach GPT-4 level. |
| 7 | `What average improvement does Self-BioRAG achieve over open-foundation models?` | **7.2% absolute** on average (and 8% Rouge-1 over RAG on long-form QA). |

On 6 or 7 click **📚 Citations**: a confidence bar (High), every passage with **✓ Verified**, `rel` score, the
supporting sentence marked in yellow, and **📄 Open** / **💡 Explain** per passage. Hover a citation number in the
answer: it shows the paper and page.

### A4 · Tables become citable (N1)
| # | Ask | Pass looks like |
|---|---|---|
| 8 | `How many snippets does the StatPearls corpus have in MedRAG?` | **301.2k snippets** (9.3k documents), MedRAG Table 3. |
| 9 | `How many documents and chunks are in Self-BioRAG's PubMed corpus?` | **36,533,377 documents, 69,743,442 chunks** (400 GB), Self-BioRAG Table 2. |
| 10 | `What accuracy does BioRAG get on MedMCQA?` | **73** (GPT-3.5 54, Llama-70B 71, NewBing 55), BioRAG Table 2. |

In 📚 Citations the table passage is shown as a table.

### A5 · Refusal + closest sentence (F4)
| # | Ask | Pass looks like |
|---|---|---|
| 11 | `What is the recommended dose of ibuprofen for children?` | **"Not answered from your papers"** — no made-up dose. Answered instantly (no model call). |
| 12 | `How do these systems handle speech or audio input?` | **Refuses** — none of the papers cover it. |

If a refused question is loosely related, a **"Closest thing your papers say (not an answer)"** box quotes the
nearest sentence with its source, so the user is never left with nothing.

### A6 · Multi-part question (N6)
| # | Ask | Pass looks like |
|---|---|---|
| 13 | `How many questions are in LitQA2? What is the recommended dose of ibuprofen for children?` | Part 1: **248 multiple-choice questions** (PaperQA2). Part 2: **"Not found in your papers"**. Two part chips. |

### A7 · Side panel follows the answers + 📄 Open source (N9)
After answer 3 (MIRAGE) look at the right-hand panel; no click is needed.
**Pass:** the panel has already opened MedRAG's page, zoomed to the **yellow** highlight of the sentence that
supports the answer (not the whole passage). Pinch / Ctrl + scroll zooms and stays sharp, drag moves, **Fit** and
**Go to highlight** work. MedRAG is two-column: the highlight stays in the right column. Press **📄 Open source**
on answer 1: the panel switches back to that answer's page. Then ask the refused question 11: the panel **keeps**
the last page (a refusal has nothing to show). The panel stays on screen for the whole chat.

### A8 · 💡 Explain + Ask next + glossary term (N11)
| # | Do | Pass looks like |
|---|---|---|
| 14 | Ask `What is RCS in PaperQA2?` | **Reranking and contextual summarization**: chunks are summarized and scored for relevance before entering the context. |
| 15 | On it press **💡 Explain** | Side panel, **Explain** tab: a short plain-English explanation labelled *"Plain-English explanation — not evidence"*, then three **Ask next** questions. Click one: it is answered with citations, or refused if the papers don't say. |
| 16 | In the Explain tab's **Ask your own follow-up** bar type `why rcs good`, press **✨**; press **✨** again; press **✨** once more, then **➤** | A precise question replaces your text (a small "Rewriting…" counter shows meanwhile), the second ✨ brings back exactly `why rcs good`, the third rewrites again and ➤ answers it with citations inside the panel. Switch to **Citation** and back: both tabs keep their content. |

### A9 · ✨ Suggested questions
On any answer press **✨ Suggested questions**.
**Pass:** three questions about these papers; one click asks it and it gets a cited answer (only questions the
papers can answer are offered).

### A10 · ✨ Prompt refiner (message bar)
| # | Do | Pass looks like |
|---|---|---|
| 17 | Type `almanac chunk size` → press **✨** | The box now holds a precise question (e.g. *"How are articles divided into chunks in Almanac?"*). Press **✨** again: your original text comes back. Send the refined one. |
| 18 | The refined question | **1,000 tokens per chunk**, divided by sections when possible (Almanac). |

Good demo: the rough wording scores just below the refusal threshold; the refined wording is answered.

### A11 · Sentence check + silent papers (N5, N8)
On answer 6 open **📚 Citations** → **Sentence check** at the bottom.
**Pass:** each sentence shows ✓ Verified / ~ Weak / ! Unverified / ○ Uncited with a meaning label (entailed /
weak); it does **not** say "meaning check is off". Under the answer: *"No evidence from: … — silence is not
disagreement"* for the papers that don't discuss it.

### A12 · Compare papers + Table check (extra, N3)
Mode **Compare papers**: `Compare how these systems retrieve medical evidence`
**Pass:** **6 rows**, one per paper (e.g. MedRAG: BM25/Contriever/SPECTER/MedCPT + RRF; Self-BioRAG: MedCPT
over PubMed/PMC/CPG/Textbook; Almanac: ada-002 embeddings, λ = 0.83; Clinfo.ai: Entrez + BM25 re-rank;
PaperQA2: dense top-k + RCS; BioRAG: specialised embedding + MeSH filtering) and a **Research Gaps** section.
📚 Citations → **Table check**: each cell ✓ / ~ / ✗ / – with a page.

### A13 · Agree? (N12)
Mode **Agree?**, one topic at a time:
| # | Topic | Pass looks like |
|---|---|---|
| 19 | `retrieval improves accuracy` | 5 papers quoted word for word with page and section; no conflicts. |
| 20 | `MedQA accuracy` | 4 papers; **⚠️ Numbers differ** (91.1%, 76.68%, 66.0% …). These are different benchmarks and setups: "numbers differ" means *look closer*, not *one paper is wrong*. |
| 21 | `adversarial prompts` | **Only one paper discusses this topic** (Almanac) — not "no conflicts". |
| 22 | `hallucination` | 5 papers, **no** number conflict (citation years like "2023a" are ignored). |

### A14 · Sidebar, export, isolation, theme
| # | Do | Pass looks like |
|---|---|---|
| 23 | Sidebar **Glossary** | Abbreviations, most used first: LLM (6 papers), RAG, CoT, RCS, MeSH, HNSW … scrolls after five. |
| 24 | **📑 .bib** and **📝 Notes** | .bib has 6 entries with the authors/years in the table above; notes list only verified citations. |
| 25 | **＋ New chat**, ask `What is MIRAGE?` | "No papers yet" — the other chat's papers are not visible. |
| 26 | Upload a PDF over 15 MB | Refused with the 15 MB message (any number of files, 200 MB per chat). |
| 27 | Round **🌙** button (top right), then shrink the window to phone width | Theme switches cleanly and the button becomes **☀️** (click it for light again); the answer buttons wrap as whole buttons; the message bar stays on one line with ✨ and ➤ fully visible. |

### A15 · The page stays usable while the CPU answers
| # | Do | Pass looks like |
|---|---|---|
| 28 | Send `How many questions does MIRAGE contain?` and, while the "Retrieving, reranking and verifying… Ns" card counts, press **💡 Explain** (or **📄 Open source**) on an earlier answer | The click works at once: the panel switches tab and shows "Explaining… Ns" (or the page). The answer card keeps counting and appears when ready; the panel then opens its top source. (One local model answers one request at a time, so the explanation itself finishes after the answer.) |
| 29 | While an answer is running type another question and press Enter | Not sent; a note says Thesora is still answering, and your text stays in the box to send afterwards. |
| 30 | Look at the boxes and the top left | No "Press Enter to submit" hints anywhere; the sidebar shows the Thesora app logo (book with a spark). |

---

## Part B · Background features (what happens behind the screen)

| Feature | What it does | How you see it working |
|---|---|---|
| **Clean extraction** | Drops running headers/footers, page numbers, arXiv stamps, author/affiliation block, figure labels, footnote links, superscript markers and the reference list; reads two-column pages column by column. | Passages in 📚 Citations read as clean paragraphs; `check_extraction.py --dropped` lists what was removed. 899/902 passages can be highlighted on their page. |
| **Hybrid retrieval (F1)** | BM25 (exact words) + MiniLM embeddings in FAISS (meaning), 20 each, merged by Reciprocal Rank Fusion (k = 60). | Q1 (exact term) and Q2 (reworded) both find the passage. |
| **Reranking + floor (F2)** | Cross-encoder re-scores candidates; best 5 kept; below 0.1 relevance dropped. | `rel` scores in 📚 Citations; Q4/Q5 put the right paper first. |
| **Paper-scoped search** | A question naming a paper ("…in MedRAG") is searched inside that paper. Only real names count: title, first author, or a system name the paper uses at least twice as often as any other paper — shared terms like *PubMed* never scope a question. | Q9 finds Self-BioRAG's table although Clinfo.ai mentions PubMed constantly. |
| **Abbreviation spell-out + table slot** | Glossary long forms are added for search; for number questions the best relevant table keeps the last slot. | Q14 (RCS), Q8–Q10 (tables). |
| **Context expansion (N2)** | The 2 best passages are sent with their neighbouring passage, so an answer split at a chunk boundary is not lost. | Long answers stay complete. `MULTI_QUERY` and `CONTEXT_HEADERS` are optional toggles (off). |
| **Abstention (F4)** | Best relevance below 0.35 → refuse **without calling the model**; the model may also refuse. Confidence = relevance + verified share + coverage. | Q11/Q12 answer instantly with a refusal. |
| **Citation verification (F3)** | Every `[n]` claim is fuzzy-matched to passage *n*; every number must appear in it (number guard). | ✓ / ! on passages; altered numbers fail. |
| **Meaning check (N8)** | Local NLI model (`nli-deberta-v3-xsmall`) labels each claim entailed / weak / contradicted against its passage. | Sentence check shows meaning labels; on by default. |
| **Self-repair (N10)** | A failing sentence gets one stricter retry; still unsupported → removed, "N claims removed" shown. | Appears only when needed; unit-tested (`tests/test_trust.py`). |
| **Answerable suggestions** | Suggested / Ask-next questions are kept only if retrieval finds a passage with relevance ≥ 0.5. | Suggested questions get answered, not refused. |
| **Real citation labels (N4)** | Authors, year, title, DOI read from page 1 (affiliation marks ♣ † ‡ stripped, ALL-CAPS titles joined). | Labels in the table at the top. |
| **Isolated, in-memory chats** | Each chat has its own index; PDFs are never written to disk; idle chats expire after 120 min. | A25. |
| **Stress test (N13)** | Adds noisy, look-alike and number-altered passages and measures citation recall/precision. | Part C step 7. |

---

## Part C · Terminal checks (step by step)

Run in Git Bash from `/c/dev/Thesora` with `.venv` active. Steps 1–3 and 5–6 need no Ollama.

**Step 1 — all unit tests** (~2 min). Expected: `Ran 117 tests ... OK`.
```bash
python -m unittest discover -s tests
```
**Step 2 — clean extraction on Sample 2.** Expected: every PDF has pages and tables (MedRAG 7, Self-BioRAG 9, BioRAG 3,
Clinfo.ai 3, Almanac 3, PaperQA2 2); "dropped" examples are only headers, authors, figure labels, footnotes, table cells.
```bash
python scripts/check_extraction.py --docs "data/papers/Sample 2" --dropped
```
**Step 3 — retrieval check on Sample 2** (~2 min). Expected: `23/23 retrieval checks pass`, `Compare covers 6/6 papers`,
labels `Jeong et al., 2024 … Zakka et al., 2023`.
```bash
python scripts/sample2_check.py
```
**Step 4 — backend check** (needs terminal 1 running). Expected: `PASS=17 FAIL=0`.
```bash
python scripts/verify_backend.py
```
**Step 5 — survey papers still pass.** Expected: `14/14 retrieval checks pass`, Compare 6/6.
```bash
python scripts/survey_check.py
```
**Step 6 — retriever comparison** (survey papers). Expected: Thesora v2 (full) **0.85 / 0.78** vs dense-only 0.60 / 0.24.
```bash
python scripts/compare_retrievers.py
```
**Step 7 — answer quality and stress test** (uses Ollama; ~10–15 min each in full).
```bash
python scripts/evaluate.py --limit 3 --no-judge
```
```bash
python scripts/stress_eval.py --limit 3
```
Expected: both finish and print their metrics. `evaluate.py`: abstention_rate 0.0 on the answerable questions.
`stress_eval.py --limit 3` (measured with the real qwen3:4b-instruct): noisy and look-alike abstention_rate **0.0**,
citation recall **1.0**; counterfactual (numbers changed) mostly answered from the changed passage — that is the
point of the test: Thesora follows its sources, so a wrong source gives a wrong number.

Record each step as **Pass / Fail / Odd**; for a Fail send the question, a screenshot with 📚 Citations open, and any
red error from either terminal.
