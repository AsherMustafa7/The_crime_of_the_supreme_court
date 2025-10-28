# scripts/extract_and_parse.py
import os
import json
import argparse
import pdfplumber
from pdf2image import convert_from_path
import pytesseract
from pathlib import Path
from data import regex_patterns as rp
import spacy
import re
import math
import difflib
from collections import defaultdict
import unicodedata
nlp = spacy.load("en_core_web_sm")

# -------------------------------------------------------------------
# Load place data
# -------------------------------------------------------------------
def load_places(path="data/indian_places.json"):
    """
    Loads place lookup JSON. Prefer 'india_5_states_sample.json' in the same directory
    as `path` if it exists; otherwise fall back to the provided path.
    """
    base_dir = os.path.dirname(path) or "."
    richer = os.path.join(base_dir, "india_5_states_sample.json")

    if os.path.exists(richer):
        chosen = richer
    elif os.path.exists(path):
        chosen = path
    else:
        raise FileNotFoundError(f"Neither '{richer}' nor '{path}' found. Place a JSON file in the data folder.")

    with open(chosen, "r", encoding="utf-8") as f:
        places = json.load(f)
    return places

# -------------------------------------------------------------------
# Detect state/district/city using both regex + JSON
# -------------------------------------------------------------------
# --- Replace your existing detect_location with the following ---
# ---- Replace detect_location with improved scoring-based version ----

# ---------- Improved detect_location (drop-in) ----------

def _norm(s):
    if not s: return ""
    s = str(s)
    s = re.sub(r"[\r\n]+", " ", s)         # collapse newlines
    s = s.strip()
    s = unicodedata.normalize("NFKD", s)
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# optional alias map: add common alternatives you know (extend as needed)
ALIASES = {
    _norm("gautam buddha nagar"): ["gautam budh nagar", "gautham budh nagar", "ghaziabad-north"],  # examples
    _norm("kanpur nagar"): ["kanpur", "kanpur nagar district"]
    # add more as you discover mismatches
}

def _closest_match(token, candidates, min_ratio=0.86):
    # returns candidate,ratio or (None,0)
    if not token or not candidates: return None, 0.0
    best = None
    best_ratio = 0.0
    for c in candidates:
        r = difflib.SequenceMatcher(None, token, _norm(c)).ratio()
        if r > best_ratio:
            best_ratio = r; best = c
    if best_ratio >= min_ratio:
        return best, best_ratio
    return None, best_ratio

def detect_location(text, places, nlp_obj=None):
    """
    Strict High-Court-first detector with COURT_TO_STATE_HINTS as lists of candidate states.

    - COURT_TO_STATE_HINTS maps court-substrings -> list of candidate state names (strings).
    - For a detected court substring, we canonicalize each candidate to a places key and
      run scan_one_state on each candidate in order. If any yields a match -> return it (strict).
    - Otherwise fall back to explicit regex, global scanning, fuzzy fallback + scoring.
    Returns dict { raw, state, district, city, confidence, match_context, score_breakdown }.
    """
    if not text:
        return {"raw": None, "state": None, "district": None, "city": None,
                "confidence": 0.0, "match_context": None, "score_breakdown": {}}

    text_orig = text
    text_n = _norm(text)
    text_flat = re.sub(r"[\r\n]+", " ", text)

    def snippet_from_match(m):
        if not m: return None
        s, e = m.start(), m.end()
        start = max(0, s - 80)
        end = min(len(text), e + 80)
        return text[start:end].replace("\n", " ")

    # ----- helper: scan a single state strictly (district-first then state cities) -----
    def scan_one_state(state_key):
        st_info = places.get(state_key)
        if not st_info or not isinstance(st_info, dict):
            return None
        context_re = re.compile(r"(district|dist|tehsil|taluk|taluka|city|village|at|in|court|bench|police station)", re.I)
        norm_text = _norm(text)
        best_local = None
        best_score = -1.0

        # scan districts first
        districts_obj = st_info.get("districts", {}) or {}
        if isinstance(districts_obj, dict):
            for dname, dinfo in districts_obj.items():
                if not dname: continue
                pat = r"\b" + re.escape(_norm(dname)) + r"\b"
                m = re.search(pat, norm_text)
                if m:
                    pos = m.start()
                    score = 1.0
                    if pos < 800: score += 1.5
                    ctx_snip = text[max(0, pos-60): pos+60]
                    if context_re.search(ctx_snip): score += 1.5
                    city_found = None
                    mcs = dinfo.get("major_cities") or dinfo.get("cities") or {}
                    if isinstance(mcs, dict):
                        for cname in mcs.keys():
                            cm = re.search(r"\b" + re.escape(_norm(cname)) + r"\b", norm_text)
                            if cm:
                                city_found = cname
                                score += 0.9
                                break
                    if score > best_score:
                        best_score = score
                        best_local = {
                            "raw": city_found or dname,
                            "state": state_key,
                            "district": dname,
                            "city": city_found,
                            "confidence": round(min(0.995, 1 - (1.0 / (1.0 + score))), 3),
                            "match_context": ctx_snip,
                            "score_breakdown": {"local_score": score, "method": "state_prioritized_district_match"}
                        }

        # if no district match, check top-level state cities
        if not best_local:
            state_cities = st_info.get("major_cities") or st_info.get("cities") or {}
            if isinstance(state_cities, dict):
                for cname in state_cities.keys():
                    cm = re.search(r"\b" + re.escape(_norm(cname)) + r"\b", _norm(text))
                    if cm:
                        pos = cm.start()
                        score = 1.2
                        if pos < 800: score += 1.0
                        ctx_snip = text[max(0, pos-60): pos+60]
                        if context_re.search(ctx_snip): score += 1.2
                        best_local = {
                            "raw": cname,
                            "state": state_key,
                            "district": None,
                            "city": cname,
                            "confidence": round(min(0.995, 1 - (1.0 / (1.0 + score))), 3),
                            "match_context": ctx_snip,
                            "score_breakdown": {"local_score": score, "method": "state_prioritized_city_match"}
                        }
                        break

        return best_local

    # ----- 0) Extract court and produce a list of candidate states ----- #
    court_state_candidates = []
    is_supreme = False
    try:
        court_match = rp.court_re.search(text)
    except Exception:
        court_match = None

    if court_match:
        court_name = court_match.group(0).strip()
        uname = court_name.upper()
        if "SUPREME COURT" in uname or re.search(r"\bIN\s+THE\s+SUPREME\s+COURT\s+OF\s+INDIA\b", uname):
            is_supreme = True

        # your suggested mapping: court substring -> list of possible states
        # single primary hint (first-choice canonical mapping)
        COURT_TO_STATE_HINTS = {
            "ALLAHABAD": "Uttar Pradesh",
            "LUCKNOW": "Uttar Pradesh",
            "BOMBAY": "Maharashtra",
            "MUMBAI": "Maharashtra",
            "BENGALURU": "Karnataka",
            "BANGALORE": "Karnataka",
            "MADRAS": "Tamil Nadu",
            "CHENNAI": "Tamil Nadu",
            "CALCUTTA": "West Bengal",
            "KOLKATA": "West Bengal",
            "KERALA": "Kerala",
            "PUNJAB": "Punjab",
            "HARYANA": "Haryana",
            "CHANDIGARH": "Chandigarh",
            "DELHI": "Delhi",
            "GUJARAT": "Gujarat",
            "RAJASTHAN": "Rajasthan",
            "MADHYA PRADESH": "Madhya Pradesh",
            "UTTAR PRADESH": "Uttar Pradesh",
            "TELANGANA": "Telangana",
            "ANDHRA PRADESH": "Andhra Pradesh",
            "HIMACHAL": "Himachal Pradesh",
            "JAMMU": "Jammu and Kashmir",
            "SRINAGAR": "Jammu and Kashmir",
            "KASHMIR": "Jammu and Kashmir",
            "ASSAM": "Assam",
            "ARUNACHAL": "Arunachal Pradesh",
            "MIZORAM": "Mizoram",
            "NAGALAND": "Nagaland",
            "MEGHALAYA": "Meghalaya",
            "MANIPUR": "Manipur",
            "TRIPURA": "Tripura",
            "GOA": "Goa",
            "ODISHA": "Odisha",
            "JHARKHAND": "Jharkhand",
            "CHHATTISGARH": "Chhattisgarh",
            "SIKKIM": "Sikkim",
            "ANDAMAN": "Andaman and Nicobar Islands",
            "DADRA": "Dadra and Nagar Haveli and Daman and Diu",
            "LAKSHADWEEP": "Lakshadweep",
            "LADAKH": "Ladakh",
            "PUDUCHERRY": "Puducherry",
            "BIHAR": "Bihar",
            "PATNA": "Bihar",
            "UTTARAKHAND": "Uttarakhand",
            "NAINITAL": "Uttarakhand"
        }



        # If Supreme Court doc, try to pick referenced HC/state first (common SC phrasing)
        referenced_hint = None
        if is_supreme:
            sc_patterns = [
                r"HIGH\s+COURT\s+OF\s+([A-Z\.\s&\-]+?)(?:\s+AT\s+([A-Z\.\s\-]+))?(?:\s|,|\.)",
                r"FROM\s+THE\s+JUDGMENT\s+OF\s+THE\s+HIGH\s+COURT\s+OF\s+([A-Z\.\s&\-]+?)(?:\s+AT\s+([A-Z\.\s\-]+))?",
                r"ORDER\s+PASSED\s+BY\s+THE\s+HIGH\s+COURT\s+OF\s+([A-Z\.\s&\-]+?)(?:\s+AT\s+([A-Z\.\s\-]+))?",
                r"THE\s+STATE\s+OF\s+([A-Z\.\s&\-]+?)\b"
            ]
            candidate = None
            scan_texts = [text[:3000].upper(), text.upper()]
            for s in scan_texts:
                if candidate: break
                for pat in sc_patterns:
                    m = re.search(pat, s, re.I)
                    if m:
                        candidate = (m.group(1) or "").strip()
                        if not candidate and m.lastindex and m.lastindex >= 2:
                            candidate = (m.group(2) or "").strip()
                        break
            if candidate:
                cand_norm = _norm(candidate)
                # try exact reconcile with places keys
                for p in places.keys():
                    if cand_norm == _norm(p) or cand_norm in _norm(p) or _norm(p) in cand_norm:
                        referenced_hint = p
                        break
                # try coarse COURT_TO_STATE_HINTS lookup too
                if not referenced_hint:
                    for key, vals in COURT_TO_STATE_HINTS.items():
                        if key in candidate.upper():
                            # pick first candidate state (will be canonicalized later)
                            referenced_hint = vals[0] if isinstance(vals, list) and vals else None
                            break

        # non-supreme: look up court substrings directly
        matched_hint_values = None
        for key, vals in COURT_TO_STATE_HINTS.items():
            if key in uname:
                matched_hint_values = vals
                break

        # build final candidate list: prefer referenced_hint (from SC) then matched_hint_values
        if referenced_hint:
            # try to canonicalize referenced_hint to places keys
            cand_keys = []
            for p in places.keys():
                if p.lower() == referenced_hint.lower() or _norm(p) == _norm(referenced_hint) or _norm(referenced_hint) in _norm(p):
                    cand_keys.append(p)
            # if none canonicalized, try to use COURT_TO_STATE_HINTS for the referenced_hint
            if not cand_keys and matched_hint_values:
                # fallback to matched_hint_values if available
                for v in matched_hint_values:
                    for p in places.keys():
                        if _norm(p) == _norm(v) or _norm(v) in _norm(p):
                            cand_keys.append(p)
            # finalize
            court_state_candidates = cand_keys

        elif matched_hint_values:
            # canonicalize each candidate in matched_hint_values to places keys
            cand_keys = []
            for v in matched_hint_values:
                for p in places.keys():
                    if _norm(p) == _norm(v) or _norm(v) in _norm(p) or _norm(p) in _norm(v):
                        cand_keys.append(p)
            court_state_candidates = cand_keys

    # ----- If we have candidate states, attempt strict scan for each in order and return first hit ----- #
    if court_state_candidates:
        # de-duplicate while preserving order
        seen = set()
        ordered_candidates = []
        for ck in court_state_candidates:
            if ck not in seen:
                seen.add(ck)
                ordered_candidates.append(ck)
        for st_key in ordered_candidates:
            found = scan_one_state(st_key)
            if found:
                found["note"] = "strict_match_from_court_state"
                return found
        # if none matched in candidate states, continue to global fallback

    # ----- 1) Explicit patterns across all states ----- #
    explicit_patterns = [
        r"(?:district|dist|districts?)\s*[:\-\–]\s*([A-Z][A-Za-z0-9\-\s]+)",
        r"(?:tehsil|taluk|taluka)\s*[:\-\–]\s*([A-Z][A-Za-z0-9\-\s]+)",
        r"(?:city|town)\s*[:\-\–]\s*([A-Z][A-Za-z0-9\-\s]+)",
        r"district\s*[-\n\r\s]+([A-Z][A-Za-z0-9\-\s]+)"
    ]
    for pat in explicit_patterns:
        m = re.search(pat, text, re.I)
        if m:
            candidate = m.group(1).strip()
            cand_norm = _norm(candidate)
            for state_name, info in places.items():
                districts = info.get("districts") or {}
                if isinstance(districts, dict):
                    for dname in districts.keys():
                        if _norm(dname) == cand_norm:
                            match_snip = snippet_from_match(m)
                            return {"raw": dname, "state": state_name, "district": dname, "city": None,
                                    "confidence": 0.99, "match_context": match_snip,
                                    "score_breakdown": {"explicit_regex": 1.0}}

    # ----- 2) Global scanning (exact + fuzzy) ----- #
    gpe_set = set()
    if nlp_obj is not None:
        try:
            doc_small = nlp_obj(text[:20000])
            gpe_set = {ent.text.lower() for ent in doc_small.ents if ent.label_ == "GPE"}
        except Exception:
            gpe_set = set()

    candidates = []
    for state_name, info in places.items():
        st_norm = _norm(state_name)
        if re.search(r"\b" + re.escape(st_norm) + r"\b", text_n):
            candidates.append({"state": state_name, "district": None, "city": None, "pos": text_n.find(st_norm), "match_text": state_name})
        districts_obj = info.get("districts", {}) or {}
        if isinstance(districts_obj, dict):
            for dname in districts_obj.keys():
                if not dname: continue
                dnorm = _norm(dname)
                m = re.search(r"\b" + re.escape(dnorm) + r"\b", text_n)
                if m:
                    pos = m.start()
                    candidates.append({"state": state_name, "district": dname, "city": None, "pos": pos, "match_text": dname})
                    dinfo = districts_obj.get(dname, {}) or {}
                    mcs = dinfo.get("major_cities") or dinfo.get("cities") or {}
                    if isinstance(mcs, dict):
                        for cname in mcs.keys():
                            cm = re.search(r"\b" + re.escape(_norm(cname)) + r"\b", text_n)
                            if cm:
                                candidates.append({"state": state_name, "district": dname, "city": cname, "pos": cm.start(), "match_text": cname})
        else:
            if isinstance(districts_obj, list):
                for dname in districts_obj:
                    if not dname: continue
                    m = re.search(r"\b" + re.escape(_norm(dname)) + r"\b", text_n)
                    if m:
                        candidates.append({"state": state_name, "district": dname, "city": None, "pos": m.start(), "match_text": dname})

        state_cities = info.get("major_cities") or info.get("cities") or {}
        if isinstance(state_cities, dict):
            for cname in state_cities.keys():
                cm = re.search(r"\b" + re.escape(_norm(cname)) + r"\b", text_n)
                if cm:
                    candidates.append({"state": state_name, "district": None, "city": cname, "pos": cm.start(), "match_text": cname})

    if not candidates:
        # fuzzy fallback on capitalized phrases
        tokens = re.findall(r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}", text)
        uniq = list(dict.fromkeys(tokens))[:300]
        district_names = []
        city_names = []
        for st, info in places.items():
            dlist = info.get("districts") or {}
            if isinstance(dlist, dict):
                district_names.extend(list(dlist.keys()))
                for d, dinfo in dlist.items():
                    mcs = dinfo.get("major_cities") or dinfo.get("cities") or {}
                    if isinstance(mcs, dict):
                        city_names.extend(list(mcs.keys()))
            state_cities = info.get("major_cities") or info.get("cities") or {}
            if isinstance(state_cities, dict):
                city_names.extend(list(state_cities.keys()))
            elif isinstance(state_cities, list):
                city_names.extend(state_cities)
        district_names = list(dict.fromkeys(district_names))
        city_names = list(dict.fromkeys(city_names))

        for tok in uniq:
            tnorm = _norm(tok)
            if len(tnorm) < 3: continue
            dmatch, dr = _closest_match(tnorm, district_names, min_ratio=0.88)
            if dmatch:
                mpos = text_n.find(_norm(dmatch))
                candidates.append({"state": None, "district": dmatch, "city": None, "pos": mpos if mpos >= 0 else 999999, "match_text": dmatch, "fuzzy": dr})
                continue
            cmatch, cr = _closest_match(tnorm, city_names, min_ratio=0.88)
            if cmatch:
                mpos = text_n.find(_norm(cmatch))
                candidates.append({"state": None, "district": None, "city": cmatch, "pos": mpos if mpos >= 0 else 999999, "match_text": cmatch, "fuzzy": cr})
                continue
            for canonical, altlist in ALIASES.items():
                for alt in altlist:
                    if _norm(alt) == tnorm:
                        for stn, info in places.items():
                            if isinstance(info.get("districts"), dict) and any(_norm(d) == canonical for d in info.get("districts").keys()):
                                dname = next(d for d in info.get("districts").keys() if _norm(d) == canonical)
                                candidates.append({"state": stn, "district": dname, "city": None, "pos": text_n.find(tnorm), "match_text": dname})
                                break

    if not candidates:
        return {"raw": None, "state": None, "district": None, "city": None,
                "confidence": 0.0, "match_context": None, "score_breakdown": {}}

    # ----- 4) Score candidates and pick best -----
    best = None
    best_score = -1e9
    best_breakdown = None

    for cand in candidates:
        st = cand.get("state")
        d = cand.get("district")
        c = cand.get("city")
        pos = cand.get("pos", 999999)
        token = cand.get("match_text") or (c or d or st)
        token_norm = _norm(token) if token else ""
        breakdown = defaultdict(float)
        score = 0.0

        score += 1.0; breakdown["base"] = 1.0
        if pos < 800:
            score += 2.5; breakdown["header_bonus"] = 2.5
        ctx_segment = text_flat[max(0, pos-60): pos+60]
        if re.search(r"(district|tehsil|at|in|bench|sitting at|court of|court at|police station)", ctx_segment, re.I):
            score += 2.0; breakdown["ctx"] = 2.0
        if token_norm and token_norm in gpe_set:
            score += 1.6; breakdown["gpe"] = 1.6
        if cand.get("fuzzy"):
            score += 0.5; breakdown["fuzzy_boost"] = 0.5
        length_bonus = min(0.8, len(token_norm) / 40.0)
        score += length_bonus; breakdown["len"] = round(length_bonus, 3)

        snippet_local = text[max(0, pos-60): pos+60]
        if re.search(r"\b(v|vs|v\.)\b.*\bstate of\b", snippet_local, re.I) or re.search(r"\bstate of\s+" + re.escape(token_norm), snippet_local, re.I):
            score -= 2.0; breakdown["citation_penalty"] = -2.0
        if token_norm in {"judicature", "judgment", "judgement", "the","mon","tue","wednesday","monday","developers","election"}:
            score -= 5.0; breakdown["blacklist"] = -5.0
        if st:
            occ = len(re.findall(r"\b" + re.escape(_norm(st)) + r"\b", text_n))
            if occ > 0:
                b = min(1.0, occ * 0.15)
                score += b; breakdown["state_occ"] = round(b,3)
        pos_pen = max(0.0, (pos / max(1, len(text_flat))))
        score -= pos_pen * 0.9; breakdown["pos_penalty"] = -round(pos_pen * 0.9, 4)

        if score > best_score:
            best_score = score
            best = dict(st=st, d=d, c=c, token=token, pos=pos, snippet=snippet_local)
            best_breakdown = dict(breakdown)

    conf = 1.0 - (1.0 / (1.0 + max(0.0, best_score)))
    raw_choice = best.get("c") or best.get("d") or best.get("st")
    return {
        "raw": raw_choice,
        "state": best.get("st"),
        "district": best.get("d"),
        "city": best.get("c"),
        "confidence": float(round(conf, 3)),
        "match_context": best.get("snippet"),
        "score_breakdown": best_breakdown
    }



















# -------------------------------------------------------------------
# OCR and PDF text extraction
# -------------------------------------------------------------------
def ocr_pdf(pdf_path):
    text = ""
    try:
        images = convert_from_path(pdf_path, dpi=200)
        for img in images:
            text += pytesseract.image_to_string(img) + "\n"
    except Exception as e:
        print(f"OCR conversion error for {pdf_path}: {e}")
    return text

def extract_text(pdf_path):
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                ptext = page.extract_text()
                if ptext:
                    text += ptext + "\n"
    except Exception as e:
        print(f"pdfplumber error for {pdf_path}: {e}")
    if not text.strip():
        print(f"No text extracted via pdfplumber — using OCR for {pdf_path}")
        text = ocr_pdf(pdf_path)
    return text

# -------------------------------------------------------------------
# Case parsing logic
# -------------------------------------------------------------------
def parse_case(text, filename, seed_map, places):
    out = {
        "file_name": filename,
        "case_title": None,
        "petitioner": None,
        "respondent": None,
        "court_name": None,
        "location": {"raw": None, "state": None, "district": None, "city": None, "confidence": 0.0},
        "dates": {},
        "ipc_sections": [],
        "acts": [],
        "crime_labels": [],
        "keywords": [],
        "entities": {},
        "summary": None,
        "raw_text_path": None
    }

    # --- Case title ---
    m = rp.case_title_re.search(text)
    if m:
        out["petitioner"] = m.group("p1").strip()
        out["respondent"] = m.group("p2").strip()
        out["case_title"] = f"{out['petitioner']} vs {out['respondent']}"

    # --- Court name ---
    cm = rp.court_re.search(text)
    if cm:
        out["court_name"] = cm.group(1).strip()

    # --- IPC Sections ---
    secs = rp.section_re.findall(text)
    if secs:
        cleaned = [s for s in secs if s]
        out["ipc_sections"] = list({s.upper() for s in cleaned})

    # --- Acts ---
    acts_found = []
    for a_re in rp.act_patterns:
        if a_re.search(text):
            acts_found.append(a_re.pattern)
    out["acts"] = list(dict.fromkeys(acts_found))

    # --- DATE EXTRACTION (merged improved version) ---
    found_dates = []
    for regex in [rp.date_re_textual, rp.date_re_slash, rp.date_re_iso, rp.date_re_dot]:
        for m in regex.finditer(text):
            found_dates.append(m.group(1))

    if found_dates:
        # Choose earliest appearance (closest to judgment header)
        out["dates"]["judgment_date"] = found_dates[0]
        out["dates"]["confidence"] = 1.0 if len(found_dates) == 1 else 0.8
    else:
        out["dates"]["judgment_date"] = None
        out["dates"]["confidence"] = 0.0

    # --- Entities ---
    doc = nlp(text[:20000])
    persons = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
    gpes = [ent.text for ent in doc.ents if ent.label_ == "GPE"]
    out["entities"]["persons"] = list(dict.fromkeys(persons))
    out["entities"]["gpes"] = list(dict.fromkeys(gpes))

    # --- Seed Labeling (fixed for nested seed_map) ---
    lower = text.lower()
    labels, keywords = set(), set()

    for label, entry in seed_map.items():
        # each entry is a dict with keys: triggers, ipc_sections, acts
        trigger_list = entry.get("triggers", [])
        ipc_list = entry.get("ipc_sections", [])
        act_list = entry.get("acts", [])

        # 1️⃣ Match trigger words
        for t in trigger_list:
            if t.lower() in lower:
                labels.add(label)
                keywords.add(t)
                break

        # 2️⃣ Match IPC sections if text includes them (e.g. "Section 420")
        for sec in ipc_list:
            if re.search(rf"\b{sec}\b", lower):
                labels.add(label)
                keywords.add(f"section {sec}")
                break

        # 3️⃣ Match Acts by name
        for act in act_list:
            if act.lower() in lower:
                labels.add(label)
                keywords.add(act)
                break

    out["crime_labels"] = sorted(list(labels))
    out["keywords"] = sorted(list(keywords))


    # --- Location Detection (dual-layer) ---
    loc = detect_location(text, places)
    out["location"] = loc

    # --- Summary ---
    judg = re.search(r"(JUDGMENT|JUDGMENT:|JUDGEMENT|JUDGMENT OF THE COURT)(.*?)(\n\n|\Z)", text, re.I | re.S)
    if judg:
        s = judg.group(2).strip()
        out["summary"] = s[:1000]
    else:
        out["summary"] = text[:1000]

    return out

# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main(pdfs_folder, raw_texts_folder, output_jsonl, seed_map_path, places_path):
    os.makedirs(raw_texts_folder, exist_ok=True)
    os.makedirs(os.path.dirname(output_jsonl), exist_ok=True)

    with open(seed_map_path, "r", encoding="utf-8") as f:
        seed_map = json.load(f)
    places = load_places(places_path)

    pdf_paths = sorted(Path(pdfs_folder).glob("*.pdf"))
    if not pdf_paths:
        print("No PDFs found in", pdfs_folder)
        return

    with open(output_jsonl, "w", encoding="utf-8") as outf:
        for pdf_path in pdf_paths:
            print("Processing:", pdf_path.name)
            text = extract_text(str(pdf_path))

            txt_name = Path(raw_texts_folder) / (pdf_path.stem + ".txt")
            with open(txt_name, "w", encoding="utf-8") as tf:
                tf.write(text)

            parsed = parse_case(text, pdf_path.name, seed_map, places)
            parsed["raw_text_path"] = str(txt_name)
            outf.write(json.dumps(parsed, ensure_ascii=False) + "\n")

    print("✅ Done. Output:", output_jsonl)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdfs_folder", default="pdfs")
    parser.add_argument("--raw_texts", default="raw_texts")
    parser.add_argument("--output_jsonl", default="outputs/cases.jsonl")
    parser.add_argument("--seed_map", default="data/seed_map.json")
    parser.add_argument("--places", default="data/indian_places.json")
    args = parser.parse_args()
    main(args.pdfs_folder, args.raw_texts, args.output_jsonl, args.seed_map, args.places)
