"""Keyword overlap and manually implemented smoothed TF-IDF cosine retrieval."""
from __future__ import annotations

import math
import re
from collections import Counter


def tokens(text: str) -> list[str]:
    """Lowercase ASCII alphanumeric tokens, no stemming or stop-word removal."""
    return re.findall(r"[a-z0-9]+", text.lower())


def retrieve(documents: list[dict], query: str, role: str, valid_roles: set[str],
             method: str = "tfidf", limit: int = 3) -> list[dict]:
    """Filter before deduplication, corpus statistics, scoring, counts or rendering."""
    if role not in valid_roles:
        raise ValueError("Invalid requester role")
    if method not in {"keyword", "tfidf"} or limit < 0:
        raise ValueError("Invalid retrieval method or result limit")
    allowed = [d for d in documents if role in d["allowed_roles"]]
    unique, origins, bodies = [], set(), set()
    for document in sorted(allowed, key=lambda d: d["id"]):
        origin = document.get("origin_id") or document["id"]
        fingerprint = tuple(tokens(document["body"]))
        if origin in origins or fingerprint in bodies:
            continue
        origins.add(origin)
        bodies.add(fingerprint)
        unique.append(document)
    query_tokens = tokens(query)
    if not query_tokens or not unique or limit == 0:
        return []
    counts = [Counter(tokens(d["title"] + " " + d["body"])) for d in unique]
    df = Counter(token for count in counts for token in count)
    idf = {token: math.log((1 + len(unique)) / (1 + freq)) + 1 for token, freq in df.items()}
    # OOV terms have no coordinates in the fitted authorised vocabulary.
    qcounts = Counter(t for t in query_tokens if t in idf)
    if not qcounts:
        return []
    def vector(count: Counter) -> dict[str, float]:
        return {t: (1 + math.log(n)) * idf[t] for t, n in count.items() if t in idf}
    qvector = vector(qcounts)
    qnorm = math.sqrt(sum(v * v for v in qvector.values()))
    matches = []
    for document, count in zip(unique, counts):
        if method == "keyword":
            score = float(len(set(qcounts) & set(count)))
        else:
            dvector = vector(count)
            norm = math.sqrt(sum(v * v for v in dvector.values()))
            score = sum(v * dvector.get(t, 0) for t, v in qvector.items()) / (qnorm * norm) if norm else 0
        if score > 0:
            matches.append(dict(id=document["id"], title=document["title"], score=score,
                                snippet=document["body"][:120]))
    matches.sort(key=lambda item: (-item["score"], item["id"]))
    return [dict(item, rank=index) for index, item in enumerate(matches[:limit], 1)]
