# rag-doctor

> Catches RAG retrieval failure **before** the LLM confidently makes something up.

## The problem

RAG systems fail silently. When your vector search returns the wrong chunks, the LLM doesn't say "I don't know" — it generates a confident, plausible-sounding wrong answer from whatever it received.

**Without rag-doctor:**
```
User:  What was Q3 2024 revenue?
RAG:   [returns chunks about company history, headcount, office locations]
LLM:   "Q3 2024 revenue was approximately $32M, up 12% year-over-year."
                                                          ↑ hallucination
```

**With rag-doctor:**
```
⚠️ Retrieval likely failed.
Reasons:
- Lexical overlap 0% below threshold (30%). Missing: q3, 2024, revenue
- Relevance score 1/5 — context judged insufficient
- Coverage gap: key terms absent from context: q3, 2024
Suggestion: rephrase your question or check the source documents.
```

## How it works

```
User question
      │
      ▼
[Your retriever]   ←── vector DB, BM25, whatever you use
      │
      │  retrieved chunks
      ▼
[rag-doctor]  ◄── runs 3 checks ( ~5ms offline · ~200ms with Groq )
      │
   FAIL? ──── Yes ──► structured failure message  (shown to user, LLM never called)
      │
     No
      │
      ▼
[Your LLM]   ←── retrieval looks healthy, safe to generate
      │
      ▼
   Answer
```

## Install

```bash
git clone https://github.com/yourname/rag-doctor
cd rag-doctor
pip install -r requirements.txt
```

**Groq API key** (free, no credit card):

1. Go to [console.groq.com](https://console.groq.com) and sign up
2. Create an API key
3. Export it: `export GROQ_API_KEY=gsk_...`

> The key is only needed for the **relevance check** (Check 2). Checks 1 and 3 run fully offline — rag-doctor works without a key.

## Quick start

```python
from rag_doctor import guard_answer

question = "What was Q3 2024 revenue?"
chunks = your_retriever.search(question)

failure = guard_answer(question, chunks)
if failure:
    return failure                          # bad retrieval — show this to user
return your_llm.generate(question, chunks)  # good retrieval — proceed normally
```

## Integration pattern

Drop `guard_answer` between your retriever and your LLM. That's the entire integration.

```python
from rag_doctor import check_retrieval, guard_answer, CheckResult

# Minimal — one line between retriever and LLM
def rag_pipeline(question: str) -> str:
    chunks = retriever.search(question)

    failure = guard_answer(question, chunks)
    if failure:
        return failure

    return llm.generate(question, context=chunks)


# Full result — for logging, observability, dashboards
def rag_pipeline_verbose(question: str) -> str:
    chunks = retriever.search(question)
    result: CheckResult = check_retrieval(question, chunks)

    logger.info("rag_doctor", passed=result.passed, details=result.details)

    if not result.passed:
        return guard_answer(question, chunks)

    return llm.generate(question, context=chunks)
```

## The three checks

| # | Check | Runs offline? | Catches |
|---|---|---|---|
| 1 | **Lexical overlap** | Yes | Question words completely absent from chunks |
| 2 | **Self-rated relevance** | No (Groq free tier) | Semantically irrelevant chunks |
| 3 | **Coverage gap** | Yes | Specific entities / years / terms from question missing in context |

All three must pass for `result.passed = True`. If the Groq API is unavailable, Check 2 is skipped and the other two still run — no crash, no silent failure.

### Check 1 — Lexical overlap

Tokenizes the question into content words (lowercased, stopwords removed). Tokenizes all chunks the same way. Checks what fraction of the question's content words appear anywhere in the retrieved text. Flags if below **30%** (configurable).

*Example:* Question has words `["q3", "2024", "revenue", "compare"]`. None appear in chunks → 0% overlap → flagged.

### Check 2 — Self-rated relevance

Sends question + chunks to `llama-3.1-8b-instant` on Groq with a strict prompt: *"On a scale of 1-5, do these chunks contain ENOUGH information to fully answer the question? Reply with ONLY a single integer."* Flags if score ≤ **2** (configurable).

Uses Groq's free tier — fast (~150ms), costs nothing.

### Check 3 — Coverage gap

Extracts specific entities from the question using regex:
- Years: `2024`, `1999`
- Quarters: `Q3`, `q1`
- Capitalized proper nouns: `OpenAI`, `London`
- Quoted phrases: `"gross margin"`

Checks each against the retrieved text. Flags if **any** are completely absent.

## Configuration

Thresholds are configurable per call — no config files needed:

```python
result = check_retrieval(
    question,
    chunks,
    lexical_threshold=0.4,   # default 0.3 — raise to be stricter
    relevance_threshold=3,   # default 2   — raise to be stricter
)

failure = guard_answer(
    question,
    chunks,
    lexical_threshold=0.4,
    relevance_threshold=3,
)
```

## Run the demo

```bash
python3 examples.py
```

No Groq key needed — the two offline checks are enough to catch the demo failure case. Add your key to also see the LLM relevance score:

```bash
GROQ_API_KEY=gsk_... python3 examples.py
```

Expected output:

```
────────────────────────────────────────────────────────────────
SCENARIO 1 — Bad retrieval (retriever returned the wrong document)
────────────────────────────────────────────────────────────────
Question : What was Q3 2024 revenue and how did it compare to Q3 2023?
Chunks   : 4 chunks about company history / headcount / mission

  Lexical overlap  0%   missing=['2023', '2024', 'compare', 'q3', 'revenue']
  Relevance score  1/5
  Coverage gap     missing=['2023', '2024', 'q3']

⚠️ Retrieval likely failed.
Reasons:
- Lexical overlap 0% below threshold (30%). Missing: 2023, 2024, compare, q3, revenue
- Relevance score 1/5 — context judged insufficient
- Coverage gap: key terms absent from context: 2023, 2024, q3
Suggestion: rephrase your question or check the source documents.

────────────────────────────────────────────────────────────────
SCENARIO 2 — Good retrieval (chunks actually contain the answer)
────────────────────────────────────────────────────────────────
Question : What was Q3 2024 revenue and how did it compare to Q3 2023?
Chunks   : 3 chunks with revenue figures

  Lexical overlap  80%   missing=['compare']
  Relevance score  5/5
  Coverage gap     missing=[]

✅ Retrieval healthy — safe to call your LLM.
```

## API reference

### `check_retrieval(question, retrieved_chunks, *, lexical_threshold=0.3, relevance_threshold=2) → CheckResult`

Runs all three checks. Returns a `CheckResult`.

### `guard_answer(question, retrieved_chunks, *, lexical_threshold=0.3, relevance_threshold=2) → str | None`

Convenience wrapper. Returns `None` if retrieval passed (safe to call LLM), or a formatted failure string to show the user.

### `CheckResult`

```python
@dataclass
class CheckResult:
    passed: bool          # True only if all three checks pass
    reasons: list[str]    # one human-readable reason per failed check
    details: dict         # raw scores — use for logging and observability
```

`details` shape:

```python
{
    "lexical_overlap": {
        "ratio": 0.0,                           # 0.0–1.0
        "missing_words": ["q3", "revenue"],     # content words not found
    },
    "relevance_score": {
        "score": 1,                             # 1–5, or None if skipped
        "status": "ok",                         # ok | skipped_no_key | error: ...
    },
    "coverage_gap": {
        "missing_entities": ["q3", "2024"],     # entities absent from context
        "checked_entities": ["q3", "2024"],     # all entities extracted from question
    },
}
```

## Known limitations

- **Plausible but wrong date** — if Q3 2023 data is returned for a Q3 2024 question, both "Q3" and "2023" appear in the chunks so the lexical and coverage checks pass. This requires date-aware retrieval, not a diagnostic wrapper.
- **Short or vague questions** ("What's the refund policy?") — few content words means low signal from the lexical check. Rely on the Groq relevance score, or tune `lexical_threshold` down.
- **Non-English** — stopword list is English only. Other languages will have reduced lexical check accuracy.

## License

MIT
