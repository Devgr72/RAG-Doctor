"""
rag-doctor demo — shows retrieval failure detection in action.

Run:
    python3 examples.py                          # offline (2 of 3 checks)
    GROQ_API_KEY=gsk_... python3 examples.py     # all 3 checks
"""
from rag_doctor import check_retrieval, guard_answer

SEP = "─" * 64


def print_details(result):
    lex = result.details["lexical_overlap"]
    rel = result.details["relevance_score"]
    cov = result.details["coverage_gap"]
    print(f"  Lexical overlap  {lex['ratio']:.0%}   missing={lex['missing_words']}")
    score_str = str(rel["score"]) + "/5" if rel["score"] is not None else f"skipped ({rel['status']})"
    print(f"  Relevance score  {score_str}")
    print(f"  Coverage gap     missing={cov['missing_entities']}")


# ── SCENARIO 1: Bad retrieval ────────────────────────────────────────────────

question = "What was Q3 2024 revenue and how did it compare to Q3 2023?"

bad_chunks = [
    "The company was founded in 2012 and is headquartered in San Francisco, California.",
    "We employ over 1,200 people across 8 offices worldwide.",
    "Our mission is to make enterprise software accessible to mid-market companies.",
    "The CEO joined in 2019 after a decade at a Fortune 500 technology firm.",
]

print(SEP)
print("SCENARIO 1 — Bad retrieval (retriever returned the wrong document)")
print(SEP)
print(f"Question : {question}")
print(f"Chunks   : {len(bad_chunks)} chunks about company history / headcount / mission\n")

result = check_retrieval(question, bad_chunks)
print_details(result)
print()
print(guard_answer(question, bad_chunks))

# ── SCENARIO 2: Good retrieval ───────────────────────────────────────────────

good_chunks = [
    "Q3 2024 revenue came in at $47.2M, an 18% year-over-year increase.",
    "For the same period, Q3 2023 revenue was $40.0M, driven by new enterprise contracts.",
    "The growth from Q3 2023 to Q3 2024 reflects strong customer retention and upsell activity.",
]

print()
print(SEP)
print("SCENARIO 2 — Good retrieval (chunks actually contain the answer)")
print(SEP)
print(f"Question : {question}")
print(f"Chunks   : {len(good_chunks)} chunks with revenue figures\n")

result2 = check_retrieval(question, good_chunks)
print_details(result2)
print()
failure = guard_answer(question, good_chunks)
if failure:
    print(failure)
else:
    print("✅ Retrieval healthy — safe to call your LLM.")
