"""Retrieval-level check on the six biomedical RAG papers in data/papers/Sample 2 (no LLM needed).

Usage: python scripts/sample2_check.py            (uses "data/papers/Sample 2")
       python scripts/sample2_check.py "C:/some/folder"

Same idea as survey_check.py: for each test question it checks that the passage holding the answer is among
the passages the model would see (or that Thesora abstains for out-of-scope questions), then checks Compare
coverage, a few Agree? topics, paper names and the glossary. Every expected answer was checked in the PDFs.
Takes about 2-3 minutes on a laptop CPU.
"""
import sys, time, re, warnings, logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
from app import config
from app.pipelines.rag import ResearchAssistant

D = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "data" / "papers" / "Sample 2")
a = ResearchAssistant(); t = time.time(); a.ingest_folder(D); print(f"ingest {time.time()-t:.0f}s, {len(a.store)} chunks")
Q = [  # feature, question, regex the answer passage must contain (None = must abstain)
 ("F1 exact term", "What does RRF-2 combine in MedRAG?", r"RRF-2 \(fusion of BM25 and MedCPT"),
 ("F1 meaning", "Which public API did Clinfo.ai use to fetch PubMed abstracts?", r"Entrez|E-utilities"),
 ("F1", "How many questions does MIRAGE contain?", r"7,663"),
 ("F2 rerank", "Which embedding model does Almanac use?", r"text-embedding-ada-002"),
 ("F2 rerank", "Which retriever does Self-BioRAG use?", r"MedCPT"),
 ("F3 numbers", "How much does MedRAG improve accuracy over chain-of-thought prompting?", r"18%"),
 ("F3 numbers", "What average improvement does Self-BioRAG achieve over open-foundation models?", r"7\.2%"),
 ("F4 abstain", "What is the recommended dose of ibuprofen for children?", None),
 ("F4 abstain", "How do these systems handle speech or audio input?", None),
 ("N1 table", "How many snippets does the StatPearls corpus have in MedRAG?", r"301\.2k"),
 ("N1 table", "How many documents and chunks are in Self-BioRAG's PubMed corpus?", r"36,533,377"),
 ("N1 table", "What accuracy does BioRAG get on MedMCQA?", r"MedMCQA\|54\|51\|71"),
 ("N5 silent", "Which four corpora does MedRAG collect?", r"StatPearls"),
 ("N6 part 1", "How many questions are in LitQA2?", r"248"),
 ("N11 glossary", "What is RCS in PaperQA2?", r"reranking and contextual\s+summarization"),
 ("Almanac", "How many clinical scenarios were used to evaluate Almanac?", r"n = 130|130"),
 ("Almanac", "How are articles divided into chunks in Almanac?", r"1,000 tokens"),
 ("PaperQA2", "How many contradictions per paper does PaperQA2 identify?", r"2\.34"),
 ("PaperQA2", "Which document parser does PaperQA2 use?", r"Grobid"),
 ("BioRAG", "How many scientific papers does BioRAG index?", r"22 million"),
 ("Clinfo.ai", "How many LLMs make up the Clinfo.ai chain?", r"four LLMs"),
 ("Clinfo.ai", "How many questions are in PubMedRS-200?", r"200 questions"),
 ("Self-BioRAG", "How many instruction sets were used to train Self-BioRAG?", r"84k"),
]
ok = 0
for feature, q, rx in Q:
    chunks = a.retrieve_for(q)
    best = max((c.relevance for c in chunks), default=0.0)
    abstains = best < config.ABSTAIN_THRESHOLD
    ctx = [a._context_text(c.chunk, n) for n, c in enumerate(chunks, 1)]
    hit = next((n for n, text in enumerate(ctx, 1) if rx and re.search(rx, text)), None)
    good = abstains if rx is None else (hit is not None and not abstains)
    ok += good
    print(f"{'PASS' if good else 'FAIL'} best={best:.2f} hit@{hit} {'(abstains)' if abstains else ''} | {feature} | {q}")
    if not good and rx:
        for n, c in enumerate(chunks, 1):
            print(f"     [{n}] {c.relevance:.2f} {c.chunk.doc_id[:18]} p{c.chunk.page_number} {c.chunk.text[:90]!r}")
print(f"\n{ok}/{len(Q)} retrieval checks pass")
print("paper names:", {d[:14]: sorted(n, key=n.get, reverse=True)[:3] for d, n in a.paper_names.items()})
print("labels:", sorted(f"{(m.get('authors') or ['?'])[0].split()[-1]} et al., {m.get('year')}" for m in a.metadata.values()))
n_docs = len(a.metadata)
t = time.time(); rows = a.retriever.retrieve_across_documents("Compare how these systems retrieve medical evidence")
print(f"\nCompare covers {len({c.chunk.doc_id for c in rows})}/{n_docs} papers ({time.time()-t:.1f}s)")
for topic in ["MedCPT retriever", "PubMed corpus", "hallucination"]:
    r = a.agree(topic)
    print(f"\nAgree? '{topic}': {len(r['rows'])} papers; conflicts sev>1: {[c['reason'] for c in r['conflicts'] if c['severity'] > 1][:3]}")
    for row in r["rows"]:
        print(f"   {row['label']}: {row['position'][:110]!r}")
print("\nGlossary:", len(a.glossary), "terms;", [(g['abbr'], len(g.get('papers', []))) for g in a.glossary][:25])
