import os
import requests
import re
import time
import json
from urllib.parse import urlparse
from datetime import datetime
from typing import List, Dict, Any, Optional

from openai import OpenAI

"""
QGER.py — GDELT-only retrieval
- LLM-only query generation (via OpenRouter) ← no fallbacks
- Primary & only retrieval source: GDELT Doc API
- Merges evidence from GDELT (dedup + score + sort) for downstream modules

All mentions of DuckDuckGo and Bing have been removed.
"""

# ---------------- Config ----------------
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
LLM_MODEL = os.getenv("QGER_QUERY_MODEL", "openai/gpt-4o-mini")
client = OpenAI(base_url="https://openrouter.ai/api/v1",
                api_key=OPENROUTER_API_KEY) if OPENROUTER_API_KEY else None

# Retrieval endpoint
GDELT_DOC_API = "https://api.gdeltproject.org/api/v2/doc/doc"

# User-Agent
UA_GENERIC = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"

# Timeout
QGER_TIMEOUT = float(os.getenv("QGER_TIMEOUT", "20"))

# ---------------- Helpers ----------------

def _norm(text: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _to_ascii(s: str) -> str:
    return s.encode("ascii", "ignore").decode("ascii")


def _dedupe(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen, out = set(), []
    for it in items:
        key = (it.get("url") or "") + "|" + (it.get("title") or "")
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out


def _tokenize_ascii(s: str) -> List[str]:
    s = _to_ascii(s.lower())
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return [t for t in s.split() if t]


_STOPWORDS = {
    "the","a","an","and","or","but","of","in","on","at","by","for","to","from","with",
    "as","is","are","was","were","be","been","being","that","this","these","those",
    "it","its","into","about","over","under","after","before","between","among","via",
    "not","no","nor","without","within","than","then","so","such","if","while","when",
    "where","who","whom","which","what","why","how",
    "news","update","updates","recent","developments","breaking",
    "global","impact","analysis","report","reports","trend","trends","event","events",
    "occurred","happened","incident"
}


def _is_content_token(t: str) -> bool:
    return len(t) >= 3 and t not in _STOPWORDS


def _naive_stem(t: str) -> str:
    for suf in ("ing","ers","ies","ied","ed","es","s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            return t[:-len(suf)]
    return t


def _content_terms(s: str, max_terms: int = 10) -> List[str]:
    toks = _tokenize_ascii(s)
    out, seen = [], set()
    for t in toks:
        if _is_content_token(t):
            base = _naive_stem(t)
            if base not in seen:
                seen.add(base)
                out.append(base)
        if len(out) >= max_terms:
            break
    return out


def _extract_entities(claim: str) -> List[str]:
    ents: List[str] = []
    for m in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", claim):
        ent = _norm(m.group(1))
        if ent and ent not in ents:
            ents.append(ent)
    if not ents:
        singles = re.findall(r"\b[A-Z][a-z]+\b", claim)
        if singles:
            ents.append(" ".join(singles[:2]) if len(singles) >= 2 else singles[0])
    return ents[:5]


def _clean_claim_for_queries(claim: str) -> str:
    c = claim
    c = re.sub(r"\bvisual context suggests.*", "", c, flags=re.I)
    c = re.sub(r"\bgiving a speech.*", "", c, flags=re.I)
    c = re.sub(r"\bpress (briefing|conference).*", "", c, flags=re.I)
    c = re.sub(r"\b(flag|french flag|european union flag)\b.*", "", c, flags=re.I)
    return re.sub(r"\s+", " ", c).strip()


def _overlap_score(text: str, keywords: List[str]) -> int:
    t = _to_ascii(text).lower()
    return sum(1 for k in keywords if k in t)


def _domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""

# ---------------- LLM Query Generation (LLM-only, schema-enforced) ----------------


class QueryGenerationAgent:
    def __init__(self, model: str = LLM_MODEL):
        self.model = model

    def _sanitize_queries(self, items):
        out = []
        for q in (items or []):
            if not isinstance(q, str):
                continue
            q = q.strip()
            # hard limits & cleanup
            q = q.replace("\n", " ")
            if len(q) == 0:
                continue
            # keep it short (<= 6 words as requested)
            if len(q.split()) > 8:
                q = " ".join(q.split()[:8])
            out.append(q)
            if len(out) >= 3:  # cap at n=3 by default
                break
        return out

    def generate_queries(self, structured_claim: str, n: int = 3) -> List[str]:
        """
        STRICT: only LLM-produced queries. If LLM/client fails or shape is wrong, return [].
        """
        if not client:
            print("[QGER] No OpenRouter client configured; cannot generate queries.")
            return []

        core = _clean_claim_for_queries(structured_claim)
        ents = _extract_entities(structured_claim)
        terms = _content_terms(core)

        sys = (
            "You generate web search queries for retrieval.\n"
            "Return ONLY a JSON object of the form:\n"
            '{"queries": ["q1", "q2", "q3"]}\n'
            f"Exactly {n} strings, concise (<=6 words), ASCII only. No markdown, no explanations."
        )
        usr = f'''Claim: "{structured_claim}"

Entities (may be empty): {ents}
Topical stems: {terms[:8]}

Rules:
- Short, specific, <=6 words, ASCII only.
- Avoid generic verbs like: occurred, happened, incident.
- Prefer concrete nouns (stadium, parade, mall, festival, crowd, etc.).
- Include a geography token if implied (city/state/country).
- No quotes, operators, or punctuation beyond spaces.
'''

        try:
            resp = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": sys},
                    {"role": "user", "content": usr},
                ],
                temperature=0.2,
                response_format={"type": "json_object"},
                timeout=25,
            )
            content = (resp.choices[0].message.content or "").strip()
            data = json.loads(content)
            if not isinstance(data, dict) or "queries" not in data:
                print("[QGER] LLM returned unexpected JSON shape (no 'queries').")
                return []
            queries = self._sanitize_queries(data.get("queries"))
            if len(queries) != n:
                print(f"[QGER] LLM returned {len(queries)} queries (expected {n}).")
            return queries[:n]
        except Exception as e:
            print(f"[QGER] LLM query generation failed: {e}")
            return []


# ---------------- GDELT retrieval (single-shot) ----------------


class GDELTNewsRetrievalAgent:
    def search_once(self, query: str, maxrecords: int = 20) -> List[Dict[str, Any]]:
        params = {
            "query": query,
            "mode": "ArtList",
            "format": "json",
            "maxrecords": str(maxrecords),
            "sort": "DateDesc",
        }
        try:
            r = requests.get(
                GDELT_DOC_API,
                params=params,
                timeout=QGER_TIMEOUT,
                headers={"User-Agent": "QGER-GDELT/single/1.0"}
            )
            ctype = (r.headers.get("Content-Type") or "").lower()
            if "application/json" not in ctype:
                print(f"[GDELT] Non-JSON for '{query}'. Head: {r.text[:160]!r}")
                return []
            data = r.json()
        except Exception as e:
            print(f"[GDELT] request failed for '{query}': {e}")
            return []

        arts = data.get("articles") or data.get("documents") or data.get("artlist") or []
        if not isinstance(arts, list):
            return []

        out: List[Dict[str, Any]] = []
        for a in arts:
            title = _norm(a.get("title") or a.get("seendescription") or "")
            url = a.get("url") or a.get("seendateurl") or ""
            seendate = a.get("seendate") or a.get("date") or ""
            source = _norm(a.get("sourceCommonName") or a.get("domain") or _domain(url))
            snippet = _norm(a.get("seendescription") or "")
            if not (title and url):
                continue
            out.append({
                "source": source,
                "title": title,
                "url": url,
                "snippet": snippet,
                "seendate": seendate
            })
        return out


# ---------------- Public Module ----------------


class QGERModule:
    def __init__(self):
        self.qga = QueryGenerationAgent()
        self.gdelt = GDELTNewsRetrievalAgent()

    def _postprocess_hits(self, hits: List[Dict[str, Any]], claim_keywords: List[str]) -> List[Dict[str, Any]]:
        for h in hits:
            h["match_score"] = _overlap_score(h.get("title", ""), claim_keywords) + \
                               _overlap_score(h.get("snippet", ""), claim_keywords)
        hits = _dedupe(hits)

        def _date_key(item: Dict[str, Any]) -> datetime:
            d = item.get("seendate") or item.get("published_date") or ""
            for fmt in ("%Y%m%d%H%M%S", "%Y-%m-%d", "%Y%m%d"):
                try:
                    return datetime.strptime(d, fmt)
                except Exception:
                    continue
            return datetime.min

        hits.sort(key=lambda x: (_date_key(x), x.get("match_score", 0)), reverse=True)
        return hits

    def run(self, structured_claim: str, top_k: int = 20) -> List[Dict[str, Any]]:
        if not structured_claim or structured_claim.strip().lower() == "none":
            raise ValueError("Claim cannot be empty or 'none'.")

        core = _clean_claim_for_queries(structured_claim)
        print("[QGER] Cleaned claim:", core)

        # LLM-only query generation
        queries = self.qga.generate_queries(core, n=3)
        print("[QGER] Queries:", queries)

        if not queries:
            print("[QGER] No queries produced by LLM; skipping retrieval.")
            return []

        # For relevance filters
        entities = _extract_entities(structured_claim)
        main_entity = _norm(_to_ascii(entities[0])).lower() if entities else ""
        claim_keywords = _content_terms(core)

        hits: List[Dict[str, Any]] = []

        # ------ GDELT only ------
        for q in queries:
            rows = self.gdelt.search_once(q, maxrecords=top_k)
            # Require main entity (if extracted) and keyword overlap
            rows = [r for r in rows if (
                (not main_entity or (main_entity in _to_ascii(r["title"]).lower() or main_entity in _to_ascii(r.get("snippet", "").lower())))
                and (_overlap_score(r["title"], claim_keywords) + _overlap_score(r.get("snippet", ""), claim_keywords) >= 1)
            )]
            print(f"[QGER] GDELT hits (single) for '{q}': {len(rows)}")
            hits.extend(rows)
            time.sleep(0.08)

        print(f"[QGER] TOTAL hits from GDELT: {len(hits)}")

        if not hits:
            return []

        hits = self._postprocess_hits(hits, claim_keywords)
        return hits[:min(top_k, 20)]
