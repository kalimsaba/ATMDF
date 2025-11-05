# CSD.py

import os
import re
import json
import time
import random
from typing import Dict, Any, List
from PIL import Image
import google.generativeai as genai
from openai import OpenAI
from base64 import b64encode

os.environ["GOOGLE_API_KEY"] = "INSERT YOUR API KEY HERE" 
os.environ["OPENROUTER_API_KEY"] = os.environ.get(
    "OPENROUTER_API_KEY",
    "INSERT YOUR API KEY HERE"
)

genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
    default_headers={
        "HTTP-Referer": "http://localhost",
        "X-Title": "ATMDF local dev"
    },
)


def _json_from_text(text: str) -> Dict[str, Any] | None:
    """Try to parse JSON; also try to extract from ```json fenced blocks."""
    if not isinstance(text, str):
        return None
    text = text.strip()
    if not text:
        return None
    # direct JSON
    try:
        return json.loads(text)
    except Exception:
        pass
    # fenced block
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    return None


def _safe_llm_json(messages, model="openai/gpt-4o-mini", temperature=0.2, timeout=25, max_retries=3):
    """LLM call with backoff. Returns parsed JSON (dict) or None on failure."""
    delay = 1.0
    for _ in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                response_format={"type": "json_object"},
                timeout=timeout,
            )
            content = resp.choices[0].message.content
            obj = _json_from_text(content)
            if obj is not None:
                return obj
        except Exception:
            pass
        time.sleep(delay + random.uniform(0, 0.5))
        delay *= 1.7
    return None


def _safe_llm_text(messages, model="openai/gpt-4o-mini", temperature=0.0, timeout=25, max_retries=3) -> str | None:
    """LLM call that returns raw text (no JSON constraint)."""
    delay = 1.0
    for _ in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                timeout=timeout,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception:
            pass
        time.sleep(delay + random.uniform(0, 0.5))
        delay *= 1.7
    return None


def _truncate(s: str, n: int) -> str:
    s = (s or "").strip().replace("\n", " ")
    return (s[:n] + "…") if len(s) > n else s



_SEVERITY_TERMS = {
    "dead","deaths","killed","injured","wounded","casualties","fatal",
    "massacre","genocide","catastrophic","catastrophe","death","death toll"
}

def _tok(s: str) -> List[str]:
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return [t for t in s.split() if t]

def _has_severity(claim: str) -> bool:
    toks = set(_tok(claim))
    return any(term in toks for term in _SEVERITY_TERMS)

def _has_specifics(claim: str) -> bool:
    """Detect obvious specificity: years, months, or proper-noun sequences."""
    if re.search(r"\b(19|20)\d{2}\b", claim):  # year
        return True
    if re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)\b", claim, re.I):
        return True
    # proper noun heuristic: two consecutive words starting uppercase
    if re.search(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b", claim):
        return True
    return False

_PHENOM_MAP = {
    "flood": {"flood","floods","flooded","flooding","deluge","inundation"},
    "fire": {"fire","blaze","burning","wildfire"},
    "protest": {"protest","protests","demonstration","rally","march"},
    "snow": {"snow","blizzard","snowfall","snowstorm"},
    "rain": {"rain","downpour","storm","thunderstorm"},
    "earthquake": {"earthquake","seismic","tremor"},
    "explosion": {"explosion","blast"},
    "smoke": {"smoke","smoky","haze"},
    "hospital": {"hospital","treatment","treated","medical","clinic","patient"},
    "press": {"press","press conference","media","speaking","speech","address"},
}

def _activity_matches_claim(activity: str, claim: str) -> bool:
    atoks = set(_tok(activity))
    ctoks = set(_tok(claim))
    if atoks & ctoks:
        return True
    for syns in _PHENOM_MAP.values():
        if (atoks & syns) and (ctoks & syns):
            return True
    return False


class MixedClaimAgent:
    """
    Builds a short, unified claim in free text (no strict JSON).
    Prefers caption verbatim + one visual sentence; falls back deterministically.
    """
    def __init__(self, model: str = "openai/gpt-4o"):
        self.model = model

    def build(self, image_claim: Dict[str, Any], text_claim: Dict[str, Any]) -> str:
        # Extract parts for prompt context
        caption_text = ""
        explicit = text_claim.get("explicit_claim")
        if isinstance(explicit, dict):
            caption_text = (explicit.get("text") or "").strip()
        else:
            caption_text = (explicit or "").strip()

        activity = (image_claim.get("activity") or "").strip() or "<activity>"
        location = (image_claim.get("location") or "").strip() or "<location>"

        entities = image_claim.get("entities") or []
        ent_names: List[str] = []
        for e in entities:
            if isinstance(e, dict):
                n = (e.get("name") or "").strip()
                if n: ent_names.append(n)
            elif isinstance(e, str) and e.strip():
                ent_names.append(e.strip())
        ents_short = ", ".join(ent_names[:3])

        instruction = (
            "Write ONE concise claim to fact-check. "
            "If a caption exists, start with it verbatim. "
            "Then append one short sentence: "
            f"'Visual context suggests {activity} at {location}"
            f"{(' involving ' + ents_short) if ents_short else ''}.' "
            "Avoid hedging words (e.g., 'appears'). Keep ≤220 characters. Output plain text only."
        )
        user_ctx = (
            "CAPTION_JSON:\n" + json.dumps(text_claim, ensure_ascii=False) + "\n\n" +
            "IMAGE_JSON:\n" + json.dumps(image_claim, ensure_ascii=False)
        )

        raw = _safe_llm_text(
            [{"role": "system", "content": instruction},
             {"role": "user", "content": user_ctx}],
            model=self.model,
            temperature=0.0,
            timeout=25,
            max_retries=3
        )

        if isinstance(raw, str):
            s = raw.strip()
            # strip code fences if any
            s = re.sub(r"^```(?:\w+)?\s*|\s*```$", "", s).strip()
            s = re.sub(r"\s+", " ", s)
            if s:
                return s[:220]

        return _compose_mixed_claim(image_claim, text_claim)




def _compose_mixed_claim(image_claim: Dict[str, Any], text_claim: Dict[str, Any]) -> str:
    """Deterministic fallback used when the agent fails. Mirrors the agent's intent."""
    explicit = text_claim.get("explicit_claim")
    if isinstance(explicit, dict):
        caption_text = (explicit.get("text") or "").strip()
    else:
        caption_text = (explicit or "").strip()

    location = (image_claim.get("location") or "").strip() or "an unspecified location"
    activity = (image_claim.get("activity") or "").strip() or "an unspecified activity"

    ents = image_claim.get("entities") or []
    names = []
    for e in ents:
        if isinstance(e, dict):
            name = (e.get("name") or "").strip()
            if name:
                names.append(name)
        else:
            s = str(e).strip()
            if s:
                names.append(s)
    ent_phrase = f" involving {', '.join(names[:3])}" if names else ""

    visual_sentence = f"Visual context suggests {activity} at {location}{ent_phrase}."
    if not caption_text:
        return visual_sentence
    mixed = f"{caption_text} {visual_sentence}"
    return mixed[:220]



class LVLMImageProcessor:
    """
    Vision via OpenRouter (gpt-4o). Extract entities, location, activity,
    plus a compact natural-language summary and richer scene cues.
    """
    def __init__(self, model: str = "openai/gpt-4o"):
        self.model = model

    def process_image(self, image_path: str) -> Dict[str, Any]:
        # Validate image file first
        try:
            with open(image_path, "rb") as img_file:
                pil_img = Image.open(img_file).copy()
        except Exception as e:
            return {
                "entities": [], "location": "unknown", "activity": "unknown",
                "summary": "—",
                "objects": [], "people_count": 0, "named_people": [],
                "time_of_day": "unknown", "scene": "unknown",
                "ocr_text_top": [], "camera": "unknown", "weather": "unknown",
                "manipulation_cues": [], "quality_flags": [],
                "error": f"Failed to open image: {e}"
            }

        # Encode image as base64 for inline data URL
        try:
            with open(image_path, "rb") as f:
                img_b64 = b64encode(f.read()).decode("utf-8")
        except Exception as e:
            return {
                "entities": [], "location": "unknown", "activity": "unknown",
                "summary": "—",
                "objects": [], "people_count": 0, "named_people": [],
                "time_of_day": "unknown", "scene": "unknown",
                "ocr_text_top": [], "camera": "unknown", "weather": "unknown",
                "manipulation_cues": [], "quality_flags": [],
                "error": f"Failed to read image: {e}"
            }

        # Ask for a compact JSON with a one-sentence summary + richer cues
        system_msg = (
            "You analyze a single image and MUST return ONLY a compact JSON object:\n"
            "{\n"
            '  "entities": array<string|{name:string}>,              // top 3-5 salient\n'
            '  "location": string,                                   // short scene/setting\n'
            '  "activity": string,                                   // main visible action/event\n'
            '  "summary": string,                                    // ONE sentence: who/what/where succinctly\n'
            '  "objects": array<string>,                             // notable objects/logos/signs (≤6)\n'
            '  "people_count": integer,                              // visible persons (approx)\n'
            '  "named_people": array<string>,                        // proper names if visually obvious (≤3)\n'
            '  "time_of_day": string,                                // e.g., day, night, indoor\n'
            '  "scene": string,                                      // e.g., street, office, stadium\n'
            '  "ocr_text_top": array<string>,                        // top short words/phrases if readable (≤5)\n'
            '  "camera": string,                                     // e.g., close-up, wide shot, selfie\n'
            '  "weather": string,                                    // e.g., sunny, rainy, unknown\n'
            '  "manipulation_cues": array<string>,                   // visible artefacts/suspicions (≤5)\n'
            '  "quality_flags": array<string>                        // blur, crop, watermark, compression, etc. (≤5)\n'
            "}\n"
            "Rules: be cautious; if unsure, use 'unknown' or empty lists. Do not add keys beyond the schema. No explanations."
        )

        user_content = [
            {
                "type": "text",
                "text": (
                    "Return ONLY the specified JSON. Extract entities, location, activity, and a clear one-sentence "
                    "summary of what is happening. Include short lists for objects, OCR snippets (if legible), and "
                    "any manipulation cues (e.g., warped text, odd shadows)."
                ),
            },
            {"type": "image_url", "image_url": {"url": f"data:image/*;base64,{img_b64}"}}
        ]

        try:
            resp = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_content},
                ],
                temperature=0.0,
                response_format={"type": "json_object"},
                timeout=30,
            )
            text = resp.choices[0].message.content or ""
            obj = _json_from_text(text)
            if obj:
                # Ensure backward-compatible defaults
                obj.setdefault("entities", [])
                obj.setdefault("location", "unknown")
                obj.setdefault("activity", "unknown")
                obj.setdefault("summary", "—")
                obj.setdefault("objects", [])
                obj.setdefault("people_count", 0)
                obj.setdefault("named_people", [])
                obj.setdefault("time_of_day", "unknown")
                obj.setdefault("scene", "unknown")
                obj.setdefault("ocr_text_top", [])
                obj.setdefault("camera", "unknown")
                obj.setdefault("weather", "unknown")
                obj.setdefault("manipulation_cues", [])
                obj.setdefault("quality_flags", [])
                return obj

            return {
                "entities": [], "location": "unknown", "activity": "unknown",
                "summary": "—",
                "objects": [], "people_count": 0, "named_people": [],
                "time_of_day": "unknown", "scene": "unknown",
                "ocr_text_top": [], "camera": "unknown", "weather": "unknown",
                "manipulation_cues": [], "quality_flags": [],
                "error": "Failed to parse LVLM response", "raw_output": text
            }
        except Exception as e:
            return {
                "entities": [], "location": "unknown", "activity": "unknown",
                "summary": "—",
                "objects": [], "people_count": 0, "named_people": [],
                "time_of_day": "unknown", "scene": "unknown",
                "ocr_text_top": [], "camera": "unknown", "weather": "unknown",
                "manipulation_cues": [], "quality_flags": [],
                "error": f"OpenRouter LVLM error: {e}"
            }


class TextParser:
    def __init__(self, model="openai/gpt-4o-mini"):
        self.model = model

    def _heuristic_parse(self, caption: str) -> Dict[str, Any]:
        """Deterministic fallback so we NEVER emit an OpenRouter error string."""
        s = (caption or "").strip()
        # crude time/location guesses
        time_hint = "unknown"
        m_time = re.search(r"(19|20)\d{2}", s)
        if m_time:
            time_hint = m_time.group(0)

        loc_hint = "unknown"
        m_loc = re.search(r"\b(in|at|near)\s+([A-Z][A-Za-z .,&-]+)", s)
        if m_loc:
            loc_hint = m_loc.group(2).strip()

        framing = "emphatic" if re.search(r"(!|\bscary\b|\bshocking\b|\bterrifying\b)", s, re.I) else None

        return {
            "explicit_claim": {"text": s} if s else {},
            "implied_claim": None,
            "time": time_hint,
            "location": loc_hint,
            "framing": framing
        }

    def parse_caption(self, caption: str) -> Dict[str, Any]:
        prompt = f"""
From the following sentence, extract the central factual claim.
Identify the subject, action/event, location, and time.
If emotional framing is present, annotate it.

Sentence: "{caption}"
Return ONLY JSON with keys: explicit_claim, implied_claim, time, location, framing
""".strip()
        obj = _safe_llm_json([{"role": "user", "content": prompt}],
                             model=self.model, temperature=0.3, timeout=25, max_retries=3)
        if obj is None:
            return self._heuristic_parse(caption)

        obj.setdefault("explicit_claim", {})
        obj.setdefault("implied_claim", None)
        obj.setdefault("time", "unknown")
        obj.setdefault("location", "unknown")
        obj.setdefault("framing", None)
        return obj


class ClaimCombiner:
    def __init__(self, model="openai/gpt-4o-mini"):
        self.model = model
        self.mixed_agent = MixedClaimAgent(model=model)

    def _fallback_combine(self, image_claim: Dict, text_claim: Dict) -> Dict[str, Any]:
        """If upstream error exists, return a MIXED unified claim (caption + image features)."""
        mixed = _compose_mixed_claim(image_claim, text_claim)
        return {
            "consistency": "unknown",
            "unified_claim": mixed,
            "conditional_claim": ""
        }

    def _soft_promote_consistency(self, combined_obj: Dict[str, Any],
                                  image_claim: Dict[str, Any],
                                  text_claim: Dict[str, Any]) -> Dict[str, Any]:
        """
        Promote consistency from 'unknown' -> 'consistent' when:
          - image activity matches claim text (lexicon overlap), AND
          - the claim lacks specifics (no date/place/casualty terms).
        """
        try:
            claim_text = combined_obj.get("unified_claim", "") or ""
            activity = (image_claim.get("activity") or "")
            if (combined_obj.get("consistency", "unknown") == "unknown"
                and _activity_matches_claim(activity, claim_text)
                and not _has_specifics(claim_text)
                and not _has_severity(claim_text)):
                combined_obj["consistency"] = "consistent"
        except Exception:
            pass
        return combined_obj

    def combine_claims(self, image_claim: Dict, text_claim: Dict) -> Dict[str, Any]:
        # If any side errored, return a safe mixed unified claim
        if image_claim.get("error") or text_claim.get("error"):
            return self._fallback_combine(image_claim, text_claim)

        # Build the mixed unified claim via the single AGENT (free-form; deterministic fallback inside)
        mixed_unified = self.mixed_agent.build(image_claim, text_claim)

        # Ask the LLM ONLY to judge consistency and (optionally) suggest a conditional
        prompt = f"""
You are a claim consistency evaluator. The caption expresses a textual claim; the LVLM output describes visual context.
Determine whether the textual claim is supported by, contradicted by, or not verifiable from the visual context.

Visual (LVLM) Claim JSON:
{json.dumps(image_claim, indent=2)}

Textual (Caption) Claim JSON:
{json.dumps(text_claim, indent=2)}

Mixed Unified Claim (caption + LVLM context):
"{mixed_unified}"

Return ONLY JSON:
{{
  "consistency": "consistent" | "contradictory" | "unknown",
  "unified_claim": "{mixed_unified}",
  "conditional_claim": ""
}}
""".strip()

        obj = _safe_llm_json(
            [{"role": "user", "content": prompt}],
            model=self.model,
            temperature=0.2,
            timeout=25,
            max_retries=3
        )
        if obj is None:
            obj = self._fallback_combine(image_claim, text_claim)
        else:
            # Normalize and lock the unified_claim to the mixed version (so it’s always blended)
            obj.setdefault("consistency", "unknown")
            obj["unified_claim"] = mixed_unified
            obj.setdefault("conditional_claim", "")

            # --- TURN OFF CONTRADICTORY DETECTION: coerce to 'unknown' ---
            if str(obj.get("consistency", "")).lower() == "contradictory":
                obj["consistency"] = "unknown"
                obj["conditional_claim"] = ""

        # ---- Soft consistency promotion (generic/descriptive alignment) ----
        obj = self._soft_promote_consistency(obj, image_claim, text_claim)
        return obj


# ---------------- Top-level CSD module ----------------

class CSDModule:
    def __init__(self):
        self.image_processor = LVLMImageProcessor()
        self.text_parser = TextParser()
        self.claim_combiner = ClaimCombiner()

    def _mk_qger_hints(self, image_claim: Dict[str, Any], text_claim: Dict[str, Any]) -> Dict[str, Any]:
        # Compact hints to guide retrieval modules (e.g., DDG/GDELT)
        ents: List[str] = []
        for e in (image_claim.get("entities") or []):
            if isinstance(e, dict):
                n = (e.get("name") or "").strip()
                if n:
                    ents.append(n)
            elif isinstance(e, str) and e.strip():
                ents.append(e.strip())
        # de-dupe & cap
        seen, ents_out = set(), []
        for x in ents:
            if x not in seen:
                seen.add(x)
                ents_out.append(x)
            if len(ents_out) >= 5:
                break

        # Include a few extra visual keywords when available (summary/objects/ocr)
        extra_terms: List[str] = []
        for k in (image_claim.get("objects") or [])[:3]:
            if isinstance(k, str) and k.strip():
                extra_terms.append(k.strip())
        for k in (image_claim.get("ocr_text_top") or [])[:2]:
            if isinstance(k, str) and k.strip():
                extra_terms.append(k.strip())
        if isinstance(image_claim.get("summary"), str):
            extra_terms.append(image_claim["summary"])

        return {
            "activity": image_claim.get("activity", ""),
            "location": text_claim.get("location") or image_claim.get("location") or "",
            "entities": ents_out,
            "keywords": extra_terms[:6]
        }

    def run(self, image_path: str, caption: str) -> Dict[str, Any]:
        print("Processing image...")
        image_claim = self.image_processor.process_image(image_path)

        print("Parsing caption...")
        text_claim = self.text_parser.parse_caption(caption)

        print("Combining claims...")
        combined = self.claim_combiner.combine_claims(image_claim, text_claim)

        qger_hints = self._mk_qger_hints(image_claim, text_claim)

        # --- TURN OFF CONTRADICTORY SHORT-CIRCUIT: do NOT auto-Refute ---
        # (We still return the combined structure, letting downstream modules decide.)
        return {
            "image_claim": image_claim,
            "text_claim": text_claim,
            "combined_claim": combined,
            "qger_hints": qger_hints
        }
