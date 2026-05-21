import re
import os

STOPWORDS = {
    'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
    'should', 'may', 'might', 'shall', 'can', 'what', 'how', 'when', 'where',
    'who', 'which', 'why', 'in', 'on', 'at', 'to', 'for', 'of', 'and', 'or',
    'but', 'not', 'with', 'this', 'that', 'it', 'its', 'about', 'me', 'my',
    'i', 'you', 'your', 'we', 'our', 'tell', 'give', 'show', 'find', 'get',
    'if', 'so', 'as', 'by', 'from', 'than', 'then', 'also', 'all', 'any',
    'each', 'more', 'most', 'into', 'over', 'after', 'before', 'between',
    'much', 'such', 'no', 'up', 'out', 'only', 'same', 'too', 'very', 'just',
    'because', 'while', 'through', 'during', 'he', 'she', 'they', 'his',
    'her', 'their', 'them', 'these', 'those', 'being', 'had', 'did', 'does',
}


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r'\b[a-zA-Z0-9]+\b', text.lower())
    return {t for t in tokens if t not in STOPWORDS and len(t) > 1}


def lexical_overlap(question: str, chunks: list[str], threshold: float = 0.3) -> dict:
    q_words = _tokenize(question)
    if not q_words:
        return {"passed": True, "ratio": 1.0, "missing_words": [], "reason": None}

    context = " ".join(chunks)
    ctx_words = _tokenize(context)
    found = q_words & ctx_words
    missing = sorted(q_words - ctx_words)
    ratio = len(found) / len(q_words)
    passed = ratio >= threshold

    return {
        "passed": passed,
        "ratio": round(ratio, 3),
        "missing_words": missing,
        "reason": None if passed else (
            f"Lexical overlap {ratio:.0%} below threshold ({threshold:.0%}). "
            f"Missing: {', '.join(missing[:5])}"
        ),
    }


def self_rated_relevance(question: str, chunks: list[str], threshold: int = 2) -> dict:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return {"passed": True, "score": None, "status": "skipped_no_key", "reason": None}

    context = "\n\n".join(chunks)[:4000]
    prompt = (
        f"You are a strict retrieval grader. "
        f"Question: {question}. "
        f"Retrieved context: {context}. "
        f"On a scale of 1-5, do these chunks contain ENOUGH information to fully answer the question? "
        f"Reply with ONLY a single integer 1-5, nothing else. "
        f"Be strict — if key facts are missing, score low."
    )

    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=5,
            timeout=10,
        )
        raw = response.choices[0].message.content.strip()
        match = re.search(r'[1-5]', raw)
        if not match:
            return {"passed": True, "score": None, "status": "parse_error", "reason": None}
        score = int(match.group())
        passed = score > threshold
        return {
            "passed": passed,
            "score": score,
            "status": "ok",
            "reason": None if passed else f"Relevance score {score}/5 — context judged insufficient",
        }
    except Exception as e:
        return {"passed": True, "score": None, "status": f"error: {type(e).__name__}", "reason": None}


def coverage_gap(question: str, chunks: list[str]) -> dict:
    entities: set[str] = set()

    # Years and quarter patterns
    for m in re.finditer(r'\b(20\d{2}|19\d{2})\b', question):
        entities.add(m.group().lower())
    for m in re.finditer(r'\b[Qq][1-4]\b', question):
        entities.add(m.group().lower())

    # Quoted phrases
    for m in re.finditer(r'"([^"]+)"', question):
        entities.add(m.group(1).lower())

    # Capitalized words (named entities), skip first word of sentence
    words = question.split()
    for i, word in enumerate(words):
        clean = re.sub(r'[^a-zA-Z]', '', word)
        if len(clean) > 2 and clean[0].isupper() and (i > 0 or len(words) == 1):
            entities.add(clean.lower())

    if not entities:
        return {"passed": True, "missing_entities": [], "checked_entities": [], "reason": None}

    context_lower = " ".join(chunks).lower()
    missing = [e for e in entities if e not in context_lower]
    passed = len(missing) == 0

    return {
        "passed": passed,
        "missing_entities": sorted(missing),
        "checked_entities": sorted(entities),
        "reason": None if passed else (
            f"Coverage gap: key terms absent from context: {', '.join(sorted(missing)[:5])}"
        ),
    }
