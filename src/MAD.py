# MAD.py 

import os
import re
import json
import time
import concurrent.futures
from typing import List, Dict, Any

from openai import OpenAI
import google.generativeai as genai

# ---------------- Config ----------------
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
LLM_MODEL = os.getenv("MAD_MODEL", "openai/gpt-4o-mini")
client = OpenAI(base_url="https://openrouter.ai/api/v1",
                api_key=OPENROUTER_API_KEY) if OPENROUTER_API_KEY else None

os.environ["GOOGLE_API_KEY"] = "INSERT YOUR API KEY HERE"
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

gemini_model = genai.GenerativeModel(model_name="gemini-2.5-pro")

# Runtime knobs
MAD_ROUNDS_DEFAULT = int(os.getenv("MAD_ROUNDS", "1"))
MAD_TIMEOUT_SEC = float(os.getenv("MAD_TIMEOUT_SECONDS", "18"))
MAD_MAX_RETRIES = int(os.getenv("MAD_MAX_RETRIES", "2"))
MAD_PARALLEL_AGENTS = int(os.getenv("MAD_PARALLEL_AGENTS", "4"))
MAD_MAX_EVIDENCE = int(os.getenv("MAD_MAX_EVIDENCE", "6"))
MAD_TRUNC_CHARS = int(os.getenv("MAD_TRUNC_CHARS", "180"))
MAD_EARLY_STOP = os.getenv("MAD_EARLY_STOP", "1") == "1"
MAD_FINAL_TIMEOUT = float(os.getenv("MAD_FINAL_TIMEOUT", "15"))
MAD_MAX_TOKENS = int(os.getenv("MAD_MAX_TOKENS", "300"))

PHOTO_TERMS = {"photo", "photograph", "pictured", "image", "snapshot", "pose", "posing"}


def safe_json_parse(raw: str) -> Dict[str, Any]:
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?", "", raw, flags=re.IGNORECASE).strip("` \n")
    try:
        data = json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return {"verdict": "Refute", "evidence_cited": [],
                    "rationale": f"Parse failed. Raw: {raw[:200]}", "sources": []}
        try:
            data = json.loads(m.group(0))
        except Exception:
            return {"verdict": "Refute", "evidence_cited": [],
                    "rationale": f"Parse failed. Raw: {raw[:200]}", "sources": []}
    verdict = str(data.get("verdict", "Refute")).capitalize()
    if verdict not in ("Support", "Refute"):
        verdict = "Refute"
    sources = data.get("sources", [])
    if not isinstance(sources, list):
        sources = []
    ev = data.get("evidence_cited", [])
    if not isinstance(ev, list):
        ev = []
    return {
        "verdict": verdict,
        "evidence_cited": ev,
        "rationale": (data.get("rationale", "") or "")[:400],
        "sources": [str(u)[:400] for u in sources][:6]
    }

def _truncate(s: str, n: int) -> str:
    s = (s or "").strip().replace("\n", " ")
    return (s[:n] + "…") if len(s) > n else s

def _short_evidence(evidence: List[Dict[str, Any]]) -> List[str]:
    lines = []
    for i, e in enumerate(evidence[:MAD_MAX_EVIDENCE]):
        title = _truncate(e.get("title", ""), MAD_TRUNC_CHARS)
        src = _truncate(e.get("source", ""), 60)
        snip = _truncate(e.get("snippet", ""), MAD_TRUNC_CHARS)
        lines.append(f"- [{i}] {title} ({src}) :: {snip}")
    return lines

def _short_attributes(attrs: Dict[str, Any]) -> str:
    if not attrs: return "(no attributes provided)"
    img = attrs.get("image_claim") or {}
    txt = attrs.get("text_claim") or {}
    cmb = attrs.get("combined_claim") or {}
    ents = []
    for e in img.get("entities") or []:
        if isinstance(e, dict):
            n = (e.get("name") or "").strip()
            if n: ents.append(n)
        elif isinstance(e, str) and e.strip():
            ents.append(e.strip())
    parts = [
        f"Image.entities: {', '.join(ents[:6]) or '—'}",
        f"Image.location: {img.get('location','—')}",
        f"Image.activity: {img.get('activity','—')}"
    ]
    exp = txt.get("explicit_claim")
    if isinstance(exp, dict): exp = exp.get("text")
    parts.append(f"Caption.explicit: {_truncate(exp or '', 200) or '—'}")
    parts.append(f"Caption.time: {txt.get('time','—')}")
    parts.append(f"Caption.location: {txt.get('location','—')}")
    parts.append(f"Combined.consistency: {cmb.get('consistency','—')}")
    parts.append(f"Combined.unified_claim: {_truncate(cmb.get('unified_claim','') or '', 220)}")
    return "\n".join(parts)

def _json_str(obj: Any, fallback: str = "-", max_chars: int = 1000) -> str:
    try:
        s = json.dumps(obj, indent=2, ensure_ascii=False)
    except Exception:
        s = fallback
    if len(s) > max_chars:
        s = s[:max_chars] + " …(truncated)"
    return s

def _raw_blocks_from_attrs(attrs: Dict[str, Any] | None) -> str:
    if not attrs:
        return "(no raw LVLM/CSD JSON provided)"
    img = attrs.get("image_claim") or {}
    txt = attrs.get("text_claim") or {}
    cmb = attrs.get("combined_claim") or {}
    cap = txt.get("explicit_claim")
    cap_text = cap.get("text") if isinstance(cap, dict) else cap or ""
    return (
        f'Caption (raw): "{cap_text}"\n\n'
        "LVLM ImageClaim JSON:\n" + _json_str(img, max_chars=1200) + "\n\n"
        "LVLM TextClaim JSON:\n" + _json_str(txt, max_chars=1200) + "\n\n"
        "LVLM CombinedClaim JSON:\n" + _json_str(cmb, max_chars=1200)
    )

def _llm_json_openrouter(model: str, messages, temperature=0.2,
                         timeout=MAD_TIMEOUT_SEC, max_retries=MAD_MAX_RETRIES) -> Dict[str, Any]:
    if client is None:
        return {"verdict": "Refute", "evidence_cited": [],
                "rationale": "No LLM client available.", "sources": []}
    delay = 1.0
    last_err = None
    for _ in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                response_format={"type": "json_object"},
                timeout=timeout,
                max_tokens=MAD_MAX_TOKENS,
            )
            return safe_json_parse(resp.choices[0].message.content)
        except Exception as e:
            last_err = e
            time.sleep(delay)
            delay *= 1.6
    return {"verdict": "Refute", "evidence_cited": [],
            "rationale": f"LLM failed: {last_err}", "sources": []}

def _llm_json_gemini(messages, temperature=0.2,
                     timeout=MAD_TIMEOUT_SEC) -> Dict[str, Any]:
    try:
        resp = gemini_model.generate_content(
            messages,
            generation_config={
                "temperature": temperature,
                "response_mime_type": "application/json",
            },
            request_options={"timeout": timeout},
        )
        return safe_json_parse(resp.text or "")
    except Exception as e:
        return {"verdict": "Refute", "evidence_cited": [],
                "rationale": f"Gemini failed: {e}", "sources": []}

def _llm_json_gemini_grounded(prompt_text: str, temperature=0.2,
                              timeout=MAD_TIMEOUT_SEC) -> Dict[str, Any]:
    try:
        grounded_model = genai.GenerativeModel(
            model_name="gemini-2.5-pro",
            tools=[{"google_search": {}}]
        )
        resp = grounded_model.generate_content(
            [{"role": "user", "parts": [{"text": prompt_text}]}],
            generation_config={
                "temperature": temperature,
                "response_mime_type": "application/json",
            },
            request_options={"timeout": timeout},
        )
        return safe_json_parse(resp.text or "")
    except Exception as e:
        return {"verdict": "Refute", "evidence_cited": [],
                "rationale": f"Gemini grounded failed: {e}", "sources": []}



class DebateAgent:
    def __init__(self, role: str, guidelines: str, model: str = LLM_MODEL, use_gemini=False):
        self.role = role
        self.guidelines = guidelines
        self.model = model
        self.use_gemini = use_gemini

    def debate(self, claim: str, evidence: List[Dict[str, Any]],
               attributes: Dict[str, Any] | None = None,
               plausibility_mode: bool = False) -> Dict[str, Any]:
        evidence_text = "\n".join(_short_evidence(evidence)) if evidence else (
            "⚠️ No external evidence retrieved.\n"
            "Agents must analyze attributes JSON and reason about plausibility."
        )
        attr_text = _short_attributes(attributes or {})
        raw_blocks = _raw_blocks_from_attrs(attributes or {})

        prompt = f"""
You are the {self.role} Agent in a multi-agent fact-checking debate.

Global rules (apply strictly):
- Use verifiable facts from provided evidence and, if your role allows, grounded web results.
- Resolve entity/time/location coreference; if ambiguous, mark as uncertain.
- Prefer primary/official sources; then major reputable outlets. Downweight tabloids/aggregators.
- Compare publication dates to the claim’s implied time window; stale or post-hoc sources are weaker.
- If evidence conflicts, explain which is stronger (source quality, recency, specificity).
- Output MUST be valid JSON exactly as specified.

Claim:
\"{claim}\"

Evidence list (indexable by [i]):
{evidence_text}

Attributes summary (from LVLM/CSD):
{attr_text}

RAW LVLM/CSD CONTEXT:
{raw_blocks}

Role-specific guidance:
{self.guidelines}

Return JSON exactly:
{{
  "verdict":"Support"|"Refute",
  "evidence_cited":[indices_from_upstream_evidence],
  "rationale":"≤300 chars; mention strongest sources & dates",
  "sources":[
    "https://example.com/link1",
    "https://example.com/link2"
  ]
}}
""".strip()

        if self.use_gemini:
            return _llm_json_gemini_grounded(prompt)
        else:
            return _llm_json_openrouter(self.model, [{"role": "user", "content": prompt}])

class MADModule:
    def __init__(self, model: str = LLM_MODEL):
        self.model = model
        self.agents = {
            "Relevance Agent": DebateAgent(
                "Relevance",
                (
                    "Task: Determine if the claim is well-formed and matches the scope of the evidence.\n"
                    "Checklist:\n"
                    "1) Entity match: named people/orgs/places are the same.\n"
                    "2) Event match: same action/outcome (e.g., ‘gave birth’ ≠ ‘pregnant’).\n"
                    "3) Temporal match: dates/sequence align; reject mismatched timeline.\n"
                    "4) Geographic match: locations consistent.\n"
                    "5) Image–text alignment: attributes don’t contradict the claim.\n"
                    "Decision: If mismatches dominate, lean Refute; else defer to Evidence Support."
                    "The image could be placed to deceive you, ensure that the image is relevant to the caption. Think critically."
                ),
                model="openai/gpt-4o-mini"
            ),
            "Evidence Support Agent": DebateAgent(
                "Evidence Support",
                (
                    "Task: Verify the claim using ALL provided evidence AND additional grounded Google web search.\n"
                    "Procedure:\n"
                    "A) Per-evidence check: For EACH item (title/snippet/domain), locate the article via grounded search;\n"
                    "   extract who/what/when/where + publication date; classify as supports/refutes/irrelevant.\n"
                    "B) Active search: craft targeted queries (exact phrases, entities, location, year) to find primary/official\n"
                    "   confirmations (press releases, court records, org statements) and major reputable outlets.\n"
                    "C) Fusion: Resolve conflicts by weighing source reliability, independence, recency, and specificity.\n"
                    "D) Verdict rule: ‘Support’ if (i) ≥1 primary/official confirmation, OR (ii) ≥2 independent reputable outlets\n"
                    "   directly confirm the claim. If only reputable secondary reports exist with consistent details and no denials,\n"
                    "   allow Support (provisional). A charity’s refusal to identify donors for privacy is NEUTRAL (not a refutation).\n"
                    "Output: cite at least two URLs when supporting; cite strongest refuting source when refuting."
                ),
                model="openai/gpt-4o-mini",
                use_gemini=True
            ),
            "Emotional Tone Agent": DebateAgent(
                "Emotional Tone",
                (
                    "Task: Judge whether sensational framing undermines credibility while still deciding Support/Refute.\n"
                    "Heuristics: ALL CAPS, excessive exclamations, hype adjectives, certainty without attribution, anonymous ‘sources say’.\n"
                    "Downweight sensational sources lacking concrete facts/dates/attribution; upweight sober, attributable reporting.\n"
                    "Decision: Provide a verdict based on factual support; mention framing impact in ≤300-char rationale."
                ),
                model="openai/gpt-4o-mini"
            ),
            "AI Detection Agent": DebateAgent(
                "AI Detection",
                (
                    "Task: Consider whether the described photo/scene could be synthetic/manipulated using attributes+text only.\n"
                    "Checklist: anatomy/physics artifacts, inconsistent shadows/reflections, warped text/logos, odd bokeh, lighting mismatches,\n"
                    "EXIF/time/location inconsistencies implied by text vs. attributes, repetitive texture patterns.\n"
                    "Decision: If visual plausibility is low or attributes contradict the claim, lean Refute; otherwise neutral."
                ),
                model="openai/gpt-4o-mini"
            ),
        }

    def _summarize_rounds(self, rounds_dict: Dict[str, Any]) -> str:
        lines = []
        for ridx in sorted(rounds_dict.keys(), key=lambda x: int(x)):
            for aname, res in rounds_dict[ridx].items():
                v = res.get("verdict", "Refute")
                r = _truncate(res.get("rationale", ""), 140)
                lines.append(f"R{ridx}:{aname}: {v} — {r}")
        return "\n".join(lines)


    def _peer_points_from_prev_round(self, prev_round: Dict[str, Any], exclude_agent: str) -> str:
        lines = []
        for aname, res in prev_round.items():
            if aname == exclude_agent:
                continue
            v = res.get("verdict", "Refute")
            r = _truncate(res.get("rationale", ""), 180)
            ev = res.get("evidence_cited", [])
            cites = f" cites={ev}" if isinstance(ev, list) and ev else ""
            lines.append(f"- {aname}: {v} — {r}{cites}")
        return "\n".join(lines) if lines else "(no peer arguments available)"

    def _with_rebuttal_guidelines(self, base_guidelines: str, peer_text: str, round_idx: int) -> str:
        return (
            f"{base_guidelines}\n\n"
            f"DEBATE ROUND {round_idx}: Rebut peers' strongest counterpoints from the previous round.\n"
            f"Peer arguments:\n{peer_text}\n\n"
            "Instructions:\n"
            "• Explicitly address peers point-by-point (quote/paraphrase briefly) and explain why they are correct/incorrect.\n"
            "• You may revise your verdict if persuaded by stronger evidence or reasoning.\n"
            "• Keep focus on the claim, entity/time/place alignment, and concrete citations.\n"
            "• OUTPUT FORMAT MUST REMAIN THE SAME JSON SPEC AS BEFORE."
        )

    def run(self, claim: str, evidence: List[Dict[str, Any]],
            attributes: Dict[str, Any] | None = None,
            rounds: int = MAD_ROUNDS_DEFAULT) -> Dict[str, Any]:
        results = {"rounds": {}}
        for r in range(1, max(1, rounds) + 1):
            round_results = {}
            prev_round = results["rounds"].get(str(r - 1), {}) if r > 1 else {}

            with concurrent.futures.ThreadPoolExecutor(max_workers=MAD_PARALLEL_AGENTS) as ex:
                futs = {}
                for name, agent in self.agents.items():
                    if r > 1:
                        peer_text = self._peer_points_from_prev_round(prev_round, exclude_agent=name)
                        original_guidelines = agent.guidelines
                        agent.guidelines = self._with_rebuttal_guidelines(original_guidelines, peer_text, r)
                        futs[name] = ex.submit(agent.debate, claim, evidence, attributes)
                        agent.guidelines = original_guidelines
                    else:
                        futs[name] = ex.submit(agent.debate, claim, evidence, attributes)

                for name, fut in futs.items():
                    try:
                        round_results[name] = fut.result(timeout=MAD_TIMEOUT_SEC + 3.0)
                    except Exception as e:
                        round_results[name] = {"verdict": "Refute",
                                               "evidence_cited": [],
                                               "rationale": f"Agent timeout: {e}",
                                               "sources": []}
            results["rounds"][str(r)] = round_results
            if MAD_EARLY_STOP:
                votes = [res.get("verdict", "Refute") for res in round_results.values()]
                if votes.count("Support") >= 3 or votes.count("Refute") >= 3:
                    break
        final = self.final_judge(claim, results, attributes=attributes)
        results["overall_verdict"] = final["verdict"]
        results["final_judge"] = final
        return results

    def final_judge(self, claim: str, results: Dict[str, Any],
                    attributes: Dict[str, Any] | None = None) -> Dict[str, Any]:
        if client is None:
            return {"verdict": "Refute", "rationale": "No OpenRouter client available.", "sources": []}
        summary = self._summarize_rounds(results["rounds"])
        attr_text = _short_attributes(attributes or {})
        raw_blocks = _raw_blocks_from_attrs(attributes or {})

        prompt = f"""
You are the Final Judge in a multi-agent fact-checking debate.

Rules:
- Aggregate agents’ verdicts. Prefer Evidence Support if it cites ≥2 reputable, independent confirmations or a primary source.
- Break ties using source quality, recency, and specificity; penalize sensational-only sources.
- Keep the rationale ≤300 chars and mention decisive sources & dates.

Claim:
"{claim}"

Attributes summary:
{attr_text}

RAW LVLM/CSD CONTEXT:
{raw_blocks}

Agent summaries:
{summary}

Return JSON exactly:
{{
  "verdict":"Support"|"Refute",
  "rationale":"≤300 chars; decisive evidence & dates",
  "sources":[
    "https://example.com/link1",
    "https://example.com/link2"
  ]
}}
""".strip()

        out = _llm_json_openrouter(self.model, [{"role": "user", "content": prompt}])
        verdict = out.get("verdict", "Refute")
        rationale = _truncate(out.get("rationale", ""), 300)
        sources = out.get("sources", []) if isinstance(out, dict) else []
        return {"verdict": verdict, "rationale": rationale, "sources": sources}
