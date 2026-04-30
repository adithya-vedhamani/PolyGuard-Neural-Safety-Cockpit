"""OpenFDA-backed medication class search + optional external HTTP tool.

Secrets (OpenFDA key, Tally/Vellum/custom bearer tokens) must come from env only.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any
from urllib.parse import quote

import requests

logger = logging.getLogger(__name__)

OPENFDA_LABEL = "https://api.fda.gov/drug/label.json"
_DEFAULT_DISCLAIMER = (
    "Research aid only — not medical advice. FDA labels may be incomplete; verify in approved prescribing information."
)


def _openfda_key_suffix() -> str:
    key = os.getenv("POLYGUARD_OPENFDA_API_KEY", "").strip()
    if not key:
        return ""
    return f"&api_key={quote(key, safe='')}"


def _fda_get(search: str, limit: int) -> dict[str, Any] | None:
    """GET openFDA label.json; returns parsed JSON or None on failure."""
    q = quote(search, safe="")
    url = f"{OPENFDA_LABEL}?search={q}&limit={int(limit)}{_openfda_key_suffix()}"
    try:
        resp = requests.get(url, timeout=14)
        if resp.status_code != 200:
            logger.warning("openfda_http_%s: %s", resp.status_code, resp.text[:200])
            return None
        return resp.json()
    except Exception as exc:  # noqa: BLE001
        logger.warning("openfda_request_failed: %s", exc)
        return None


def _first_openfda(payload: dict[str, Any] | None) -> dict[str, Any]:
    if not payload or "results" not in payload:
        return {}
    results = payload.get("results")
    if not isinstance(results, list) or not results:
        return {}
    first = results[0]
    return first if isinstance(first, dict) else {}


def _openfda_block(label: dict[str, Any]) -> dict[str, Any]:
    block = label.get("openfda")
    return block if isinstance(block, dict) else {}


def _listify(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    return [str(value).strip()]


def _snippet(text: Any, max_len: int = 380) -> str | None:
    if not text:
        return None
    if isinstance(text, list):
        text = " ".join(str(x) for x in text[:6])
    s = re.sub(r"\s+", " ", str(text)).strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 1] + "…"


def _label_link(set_id: str | None) -> str | None:
    if not set_id:
        return None
    return f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={set_id}"


# Keywords from free text / simulator tokens → openFDA pharm_class_epc strings (exact or prefix).
_KEYWORD_EPCS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("benzodiazepine", ("Benzodiazepine", "Benzodiazepine Sedative")),
    ("benzo", ("Benzodiazepine",)),
    ("nsaid", ("Nonsteroidal Anti-inflammatory Drug",)),
    ("opioid", ("Opioid Agonist", "Full Opioid Agonists")),
    ("statin", ("HMG-CoA Reductase Inhibitor",)),
    ("beta blocker", ("beta-Adrenergic Blocker",)),
    ("betablocker", ("beta-Adrenergic Blocker",)),
    ("ace inhibitor", ("Angiotensin-converting Enzyme Inhibitor",)),
    ("arb", ("Angiotensin II Receptor Blocker",)),
    ("ppi", ("Proton Pump Inhibitor",)),
    ("ssri", ("Selective Serotonin Reuptake Inhibitor",)),
    # Anticoagulant / antiplatelet (simulator warfarin_like → warfarin)
    ("warfarin", ("Vitamin K Antagonist",)),
    ("heparin", ("Thrombin Inhibitor", "Factor Xa Inhibitor")),
)


def _normalize_simulator_query(q: str) -> str:
    """Strip simulator suffixes and underscores so benzodiazepine_like → benzodiazepine."""
    raw = q.strip().lower()[:120]
    if not raw:
        return ""
    for suf in ("_like", "_analog", "_analogue", "_class", "_group", "_category"):
        if raw.endswith(suf):
            raw = raw[: -len(suf)].strip("_").strip()
    return raw.replace("_", " ").strip()


def _class_search_variants(focus: str) -> list[str]:
    """Ordered strings to try as openFDA pharm_class_epc (exact quoted) or wildcard body."""
    raw = _normalize_simulator_query(focus)
    if not raw:
        return []
    out: list[str] = []
    seen: set[str] = set()

    def add(s: str) -> None:
        t = s.strip()
        if len(t) < 3:
            return
        k = t.lower()
        if k in seen:
            return
        seen.add(k)
        out.append(t)

    compact = raw.replace(" ", "")
    # Prefer canonical FDA class strings before raw lowercase (better labels + display).
    for kw, epcs in _KEYWORD_EPCS:
        if kw in compact or kw in raw:
            for e in epcs:
                add(e)
    add(raw)
    first = raw.split()[0]
    if first != raw:
        add(first)
    if raw and " " not in raw and raw.isalpha():
        add(raw[0].upper() + raw[1:])
    return out


def _resolve_focus_drug(query_drug: str | None, regimen_drugs: list[str]) -> str:
    """Prefer explicit query_drug from client; do not silently use regimen[0] when multiple rows exist."""
    q = (query_drug or "").strip()
    if q:
        return q
    if len(regimen_drugs) == 1:
        t = str(regimen_drugs[0]).strip()
        return t
    # Multiple regimen drugs but no focus: caller should send query_drug (frontend bug otherwise).
    return ""


def _escape_fda_term(term: str) -> str:
    """Remove characters that break openFDA quoted search."""
    return re.sub(r'["\\]', " ", term).strip()[:100]


def _search_label_for_name(name: str) -> dict[str, Any]:
    """Search brand, generic, or active substance on SPL labels."""
    n = _escape_fda_term(name.strip()[:80])
    if not n:
        return {}
    data_g = _fda_get(f'openfda.generic_name:"{n}"', limit=3)
    if data_g and data_g.get("results"):
        return _first_openfda(data_g)
    data_b = _fda_get(f'openfda.brand_name:"{n}"', limit=3)
    if data_b and data_b.get("results"):
        return _first_openfda(data_b)
    # Active ingredient / substance (helps real drug stems)
    data_s = _fda_get(f'openfda.substance_name:"{n}"', limit=3)
    if data_s and data_s.get("results"):
        return _first_openfda(data_s)
    data_a = _fda_get(f'openfda.active_ingredient:"{n}"', limit=3)
    return _first_openfda(data_a) if data_a else {}


def _suggestions_by_class_probe(
    field: str,
    class_value: str,
    exclude: set[str],
    max_suggestions: int,
) -> list[dict[str, Any]]:
    rows = _suggestions_for_class(field, class_value, exclude, max_suggestions)
    if rows:
        return rows
    # Wildcard: openFDA supports *suffix / prefix* on some fields
    body = _escape_fda_term(class_value).lower()
    if len(body) >= 4:
        wild = _fda_get(f"openfda.{field}:*{body}*", limit=min(40, max(10, max_suggestions * 4)))
        if wild and wild.get("results"):
            # Reuse list builder by synthesizing a narrowed class is awkward; parse manually
            out: list[dict[str, Any]] = []
            seen: set[str] = set()
            for row in wild.get("results", []):
                if not isinstance(row, dict):
                    continue
                of = _openfda_block(row)
                brands = _listify(of.get("brand_name"))
                generics = _listify(of.get("generic_name"))
                display = (brands[0] if brands else None) or (generics[0] if generics else None)
                if not display:
                    continue
                key = display.lower()
                if key in seen or key in exclude:
                    continue
                seen.add(key)
                ar = row.get("adverse_reactions")
                ar_text = ar[0] if isinstance(ar, list) and ar else ar
                set_id = None
                if isinstance(of.get("spl_set_id"), list) and of["spl_set_id"]:
                    set_id = str(of["spl_set_id"][0])
                elif of.get("spl_set_id"):
                    set_id = str(of["spl_set_id"])
                out.append(
                    {
                        "display_name": display,
                        "generic_names": generics[:4],
                        "brand_names": brands[:4],
                        "routes": _listify(of.get("route"))[:4],
                        "adverse_reactions_snippet": _snippet(ar_text),
                        "label_link": _label_link(set_id),
                        "source_detail": f"openfda.{field}.wildcard",
                    },
                )
                if len(out) >= max_suggestions:
                    break
            return out
    return []


def _pick_pharm_class(openfda_block: dict[str, Any]) -> tuple[str | None, str | None]:
    for key in ("pharm_class_epc", "pharm_class_cs", "pharm_class_moa"):
        for item in _listify(openfda_block.get(key)):
            if len(item) > 3:
                return key, item
    return None, None


def _suggestions_for_class(
    field: str,
    pharm_class: str,
    exclude: set[str],
    max_suggestions: int,
) -> list[dict[str, Any]]:
    """List other drugs sharing FDA pharmacologic class on label."""
    pc = pharm_class.strip()[:120]
    if not pc or not field:
        return []
    search = f'openfda.{field}:"{pc}"'
    data = _fda_get(search, limit=min(50, max(10, max_suggestions * 4)))
    if not data or not data.get("results"):
        return []

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in data.get("results", []):
        if not isinstance(row, dict):
            continue
        of = _openfda_block(row)
        brands = _listify(of.get("brand_name"))
        generics = _listify(of.get("generic_name"))
        display = (brands[0] if brands else None) or (generics[0] if generics else None)
        if not display:
            continue
        key = display.lower()
        if key in seen:
            continue
        if key in exclude:
            continue
        seen.add(key)
        ar = row.get("adverse_reactions")
        if isinstance(ar, list) and ar:
            ar_text = ar[0]
        else:
            ar_text = ar
        set_id = None
        if isinstance(of.get("spl_set_id"), list) and of["spl_set_id"]:
            set_id = str(of["spl_set_id"][0])
        elif of.get("spl_set_id"):
            set_id = str(of["spl_set_id"])
        out.append(
            {
                "display_name": display,
                "generic_names": generics[:4],
                "brand_names": brands[:4],
                "routes": _listify(of.get("route"))[:4],
                "adverse_reactions_snippet": _snippet(ar_text),
                "label_link": _label_link(set_id),
                "source_detail": f"openfda.{field}",
            }
        )
        if len(out) >= max_suggestions:
            break
    return out


def _external_suggestions(drug_names: list[str]) -> list[dict[str, Any]] | None:
    url = os.getenv("POLYGUARD_MED_TOOL_URL", "").strip()
    if not url:
        return None
    headers: dict[str, str] = {"Content-Type": "application/json"}
    token = os.getenv("POLYGUARD_MED_TOOL_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        resp = requests.post(
            url,
            json={"drug_names": drug_names},
            headers=headers,
            timeout=18,
        )
        if resp.status_code >= 400:
            logger.warning("med_tool_http_%s", resp.status_code)
            return []
        payload = resp.json()
    except Exception as exc:  # noqa: BLE001
        logger.warning("med_tool_request_failed: %s", exc)
        return []
    if not isinstance(payload, dict):
        return []
    raw = payload.get("suggestions")
    if not isinstance(raw, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, dict) and item.get("display_name"):
            row = dict(item)
            row["source_detail"] = str(row.get("source_detail") or "external_tool")
            cleaned.append(row)
        elif isinstance(item, str) and item.strip():
            cleaned.append(
                {
                    "display_name": item.strip(),
                    "generic_names": [],
                    "brand_names": [],
                    "routes": [],
                    "adverse_reactions_snippet": None,
                    "label_link": None,
                    "source_detail": "external_tool",
                }
            )
    return cleaned


def build_alternatives_response(
    query_drug: str | None,
    regimen_drugs: list[str],
    max_suggestions: int,
) -> dict[str, Any]:
    errors: list[str] = []
    regimen_clean = [str(x).strip() for x in regimen_drugs if str(x).strip()][:40]
    focus = _resolve_focus_drug(query_drug, regimen_clean)
    exclude = {x.lower() for x in regimen_clean}
    if focus:
        exclude.add(focus.lower())

    external_rows: list[dict[str, Any]] = []
    ext = _external_suggestions([focus] if focus else regimen_clean[:5])
    if ext is not None:
        external_rows = ext

    if not focus and not regimen_clean:
        return {
            "focus_drug": "",
            "therapeutic_class": None,
            "suggestions": external_rows,
            "source": "external" if external_rows else "none",
            "disclaimer": _DEFAULT_DISCLAIMER,
            "errors": ["Enter a drug name or load drugs from the current episode."],
        }

    if not focus and regimen_clean:
        return {
            "focus_drug": "",
            "therapeutic_class": None,
            "therapeutic_class_field": None,
            "suggestions": external_rows,
            "source": "external" if external_rows else "none",
            "disclaimer": _DEFAULT_DISCLAIMER,
            "errors": [
                "Several medications are on this regimen; pick a focus row in the UI (or pass query_drug). "
                "The server does not guess the first medication anymore.",
            ],
        }

    # SPL name/substance search: normalize simulator tokens first (benzodiazepine_like → benzodiazepine).
    lookup = _normalize_simulator_query(focus) or focus.strip()
    label = _search_label_for_name(lookup)
    ofb = _openfda_block(label)
    pharm_field, pharm = _pick_pharm_class(ofb)

    openfda_rows: list[dict[str, Any]] = []
    if pharm and pharm_field:
        openfda_rows = _suggestions_for_class(pharm_field, pharm, exclude, max_suggestions)
    if not openfda_rows:
        # Simulator tokens (e.g. benzodiazepine_like) or class keywords: try FDA class directly.
        for cand in _class_search_variants(focus):
            rows = _suggestions_by_class_probe("pharm_class_epc", cand, exclude, max_suggestions)
            if rows:
                pharm_field, pharm = "pharm_class_epc", cand
                openfda_rows = rows
                break
    if not openfda_rows:
        for cand in _class_search_variants(focus):
            rows = _suggestions_by_class_probe("pharm_class_cs", cand, exclude, max_suggestions)
            if rows:
                pharm_field, pharm = "pharm_class_cs", cand
                openfda_rows = rows
                break

    if not openfda_rows:
        if not (pharm and pharm_field):
            errors.append(
                "Could not match this text to an FDA SPL (generic/brand/substance) or pharmacologic class. "
                "Try a generic name (e.g. diazepam), a class keyword (e.g. benzodiazepine), or load from episode.",
            )
        elif not external_rows:
            errors.append(
                "No labeled products returned for this query (try another spelling or a broader class keyword).",
            )

    merged: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for row in external_rows + openfda_rows:
        display = str(row.get("display_name", "")).strip()
        if not display:
            continue
        generics = [str(g).lower() for g in (row.get("generic_names") or []) if g]
        dedupe_key = generics[0] if generics else display.lower()
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        merged.append(row)
        if len(merged) >= max_suggestions:
            break

    source = "openfda"
    if external_rows and openfda_rows:
        source = "mixed"
    elif external_rows and not openfda_rows:
        source = "external"
    elif not external_rows and not openfda_rows:
        source = "none"

    return {
        "focus_drug": focus,
        "therapeutic_class": pharm,
        "therapeutic_class_field": pharm_field,
        "suggestions": merged,
        "source": source,
        "disclaimer": _DEFAULT_DISCLAIMER,
        "errors": errors,
    }
