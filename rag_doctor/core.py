from dataclasses import dataclass, field
from .checks import lexical_overlap, self_rated_relevance, coverage_gap


@dataclass
class CheckResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)


def check_retrieval(
    question: str,
    retrieved_chunks: list[str],
    *,
    lexical_threshold: float = 0.3,
    relevance_threshold: int = 2,
) -> CheckResult:
    lex = lexical_overlap(question, retrieved_chunks, threshold=lexical_threshold)
    rel = self_rated_relevance(question, retrieved_chunks, threshold=relevance_threshold)
    cov = coverage_gap(question, retrieved_chunks)

    reasons = [r for r in [lex["reason"], rel["reason"], cov["reason"]] if r]
    passed = not reasons

    details = {
        "lexical_overlap": {"ratio": lex["ratio"], "missing_words": lex["missing_words"]},
        "relevance_score": {"score": rel["score"], "status": rel["status"]},
        "coverage_gap": {
            "missing_entities": cov["missing_entities"],
            "checked_entities": cov["checked_entities"],
        },
    }

    return CheckResult(passed=passed, reasons=reasons, details=details)


def guard_answer(
    question: str,
    retrieved_chunks: list[str],
    *,
    lexical_threshold: float = 0.3,
    relevance_threshold: int = 2,
) -> str | None:
    result = check_retrieval(
        question,
        retrieved_chunks,
        lexical_threshold=lexical_threshold,
        relevance_threshold=relevance_threshold,
    )
    if result.passed:
        return None
    reason_lines = "\n".join(f"- {r}" for r in result.reasons)
    return (
        f"⚠️ Retrieval likely failed.\n"
        f"Reasons:\n{reason_lines}\n"
        f"Suggestion: rephrase your question or check the source documents."
    )
