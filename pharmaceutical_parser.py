"""
Structured pharmaceutical attribute parsing and compatibility evaluation.

Design principles (final optimization phase):
- Dosage form, administration route, and packaging/container are SEPARATE attributes.
  Packaging (ampoule, vial, sachet, bottle, prefilled syringe) is never interpreted as a route.
- No broad "family" equivalence: eye drops != ear drops != oral drops != nasal drops;
  injection != infusion (unless the database record explicitly states "injection or infusion");
  IM != IV != SC; tablet != capsule; syrup != suspension.
- When a query is under-specified (e.g. bare "drops", or "amp" without a form) or the database
  lacks the attribute, the outcome is PARTIAL / UNSPECIFIED and requires human review.
  Compatibility is never assumed from missing information.
- Database attributes are derived ONLY from the explicit "Drug Form" label (and explicit tokens in
  the trade name). Routes are never invented from packaging or brand names.
"""
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Compatibility outcome codes
# ---------------------------------------------------------------------------
COMPATIBLE = "COMPATIBLE"
CONFLICT = "CONFLICT"
UNSPECIFIED_IN_QUERY = "UNSPECIFIED_IN_QUERY"
UNSPECIFIED_IN_DB = "UNSPECIFIED_IN_DB"
PARTIAL = "PARTIAL_REQUIRES_REVIEW"

# Set semantics for multi-valued database attributes
SEM_ALL = "ALL_SUPPORTED"    # product supports every listed value (e.g. 'I.M. I.V. injection')
SEM_ONE_OF = "ONE_OF_UNKNOWN"  # product is exactly one of the listed values, but which one is unknown

# Query specificity of the dosage form
SPEC_EXPLICIT = "EXPLICIT"
SPEC_GENERIC = "GENERIC_FORM_FAMILY"        # e.g. bare "drops"
SPEC_PACKAGE_IMPLIED = "PACKAGE_IMPLIED"    # e.g. "amp" says container, not form

# ---------------------------------------------------------------------------
# Canonical vocabularies
# ---------------------------------------------------------------------------
FORM_ALIASES: Dict[str, str] = {
    # Oral solids
    "tab": "tablet", "tabs": "tablet", "tablet": "tablet", "tablets": "tablet",
    "قرص": "tablet", "اقراص": "tablet", "أقراص": "tablet",
    "cap": "capsule", "caps": "capsule", "capsule": "capsule", "capsules": "capsule",
    "كبسول": "capsule", "كبسولة": "capsule", "كبسولات": "capsule",
    "granules": "granules", "granule": "granules",
    "powder": "powder", "بودرة": "powder",
    "eff": "effervescent", "effervescent": "effervescent", "فوار": "effervescent",
    "lozenge": "lozenge", "lozenges": "lozenge",
    # Oral liquids
    "syr": "syrup", "syrup": "syrup", "شراب": "syrup",
    "susp": "suspension", "suspension": "suspension", "معلق": "suspension",
    "solution": "solution", "محلول": "solution",
    # Parenterals
    "inj": "injection", "injection": "injection", "injections": "injection", "حقنة": "injection", "حقن": "injection",
    "infusion": "infusion", "inf": "infusion",
    # Topicals / others
    "cream": "cream", "كريم": "cream",
    "oint": "ointment", "ointment": "ointment", "مرهم": "ointment",
    "gel": "gel", "جل": "gel",
    "lotion": "lotion", "لوشن": "lotion",
    "supp": "suppository", "suppository": "suppository", "suppositories": "suppository", "لبوس": "suppository",
    "inhaler": "inhaler", "inhalation": "inhaler", "inhalations": "inhaler",
    "spray": "spray",
    "patch": "patch",
    "shampoo": "shampoo",
}

# Multi-word specific drops phrases (checked before single tokens)
DROPS_PHRASES: List[Tuple[str, str]] = [
    ("eye drops", "eye_drops"), ("eye drop", "eye_drops"), ("ophthalmic drops", "eye_drops"),
    ("ear drops", "ear_drops"), ("ear drop", "ear_drops"), ("otic drops", "ear_drops"),
    ("nasal drops", "nasal_drops"), ("nasal drop", "nasal_drops"), ("nose drops", "nasal_drops"),
    ("oral drops", "oral_drops"), ("oral drop", "oral_drops"),
    ("نقط عين", "eye_drops"), ("قطرة عين", "eye_drops"),
    ("نقط أذن", "ear_drops"), ("نقط اذن", "ear_drops"), ("قطرة أذن", "ear_drops"), ("قطرة اذن", "ear_drops"),
    ("نقط أنف", "nasal_drops"), ("نقط انف", "nasal_drops"),
    ("نقط فم", "oral_drops"),
]
GENERIC_DROPS_ALIASES = {"drop", "drops", "gtt", "gtts", "نقط", "نقطة", "قطرة"}
ALL_DROPS_FORMS = frozenset({"oral_drops", "eye_drops", "ear_drops", "nasal_drops"})

PACKAGE_ALIASES: Dict[str, str] = {
    "amp": "ampoule", "amps": "ampoule", "ampoule": "ampoule", "ampoules": "ampoule", "ampul": "ampoule",
    "امبول": "ampoule", "أمبول": "ampoule", "امبولة": "ampoule",
    "vial": "vial", "vials": "vial", "فيال": "vial",
    "sachet": "sachet", "sachets": "sachet", "sach": "sachet", "كيس": "sachet", "أكياس": "sachet", "اكياس": "sachet",
    "bottle": "bottle", "زجاجة": "bottle",
    "syringe": "prefilled_syringe", "prefilled": "prefilled_syringe", "pfs": "prefilled_syringe",
}
# A container constrains the plausible dosage forms but does NOT determine form or route.
PACKAGE_IMPLIED_FORMS: Dict[str, FrozenSet[str]] = {
    "ampoule": frozenset({"injection", "solution"}),
    "vial": frozenset({"injection", "infusion", "powder", "solution"}),
    "sachet": frozenset({"granules", "powder", "effervescent"}),
    "bottle": frozenset({"syrup", "suspension", "solution"}),
    "prefilled_syringe": frozenset({"injection"}),
}

# Normalized (dots removed, lowercase) route tokens
ROUTE_ALIASES: Dict[str, str] = {
    "iv": "IV", "intravenous": "IV", "وريد": "IV", "وريدي": "IV",
    "im": "IM", "intramuscular": "IM", "عضل": "IM", "عضلي": "IM",
    "sc": "SC", "subcutaneous": "SC", "subcut": "SC", "sq": "SC",
    "eye": "ophthalmic", "ophthalmic": "ophthalmic", "عين": "ophthalmic",
    "ear": "otic", "otic": "otic", "أذن": "otic", "اذن": "otic",
    "nasal": "nasal", "nose": "nasal", "انف": "nasal", "أنف": "nasal",
    "oral": "oral", "فم": "oral",
    "topical": "topical", "موضعي": "topical",
    "rectal": "rectal", "شرجي": "rectal",
    "vaginal": "vaginal", "مهبلي": "vaginal",
    "sublingual": "sublingual",
}

# Routes that are part of the definition of a dosage form name (not guessed)
FORM_INHERENT_ROUTES: Dict[str, FrozenSet[str]] = {
    "eye_drops": frozenset({"ophthalmic"}),
    "ear_drops": frozenset({"otic"}),
    "nasal_drops": frozenset({"nasal"}),
    "oral_drops": frozenset({"oral"}),
    "syrup": frozenset({"oral"}),
    "effervescent": frozenset({"oral"}),
    "lozenge": frozenset({"oromucosal"}),
    "inhaler": frozenset({"inhalation"}),
}

# Explicit mapping of every 'Drug Form' label present in Final_Drug_DB.csv (33 labels).
# (forms, form_semantics, routes, route_semantics, package)
DB_FORM_LABELS: Dict[str, Tuple[FrozenSet[str], str, FrozenSet[str], str, Optional[str]]] = {
    "tablet": (frozenset({"tablet"}), SEM_ALL, frozenset({"oral"}), SEM_ALL, None),
    "capsule": (frozenset({"capsule"}), SEM_ALL, frozenset({"oral"}), SEM_ALL, None),
    "i.m. injection": (frozenset({"injection"}), SEM_ALL, frozenset({"IM"}), SEM_ALL, None),
    "syrup": (frozenset({"syrup"}), SEM_ALL, frozenset({"oral"}), SEM_ALL, None),
    "solution": (frozenset({"solution"}), SEM_ALL, frozenset(), SEM_ALL, None),
    "topical cream": (frozenset({"cream"}), SEM_ALL, frozenset({"topical"}), SEM_ALL, None),
    "eye drops": (frozenset({"eye_drops"}), SEM_ALL, frozenset({"ophthalmic"}), SEM_ALL, None),
    "inhalations": (frozenset({"inhaler"}), SEM_ALL, frozenset({"inhalation"}), SEM_ALL, None),
    "topical gel": (frozenset({"gel"}), SEM_ALL, frozenset({"topical"}), SEM_ALL, None),
    "suppositories": (frozenset({"suppository"}), SEM_ALL, frozenset({"rectal", "vaginal"}), SEM_ONE_OF, None),
    "i.v. injection or infusion": (frozenset({"injection", "infusion"}), SEM_ALL, frozenset({"IV"}), SEM_ALL, None),
    "granules": (frozenset({"granules"}), SEM_ALL, frozenset({"oral"}), SEM_ALL, None),
    "oral drop": (frozenset({"oral_drops"}), SEM_ALL, frozenset({"oral"}), SEM_ALL, None),
    "other": (frozenset(), SEM_ALL, frozenset(), SEM_ALL, None),
    "sachets": (frozenset({"granules", "powder", "effervescent"}), SEM_ONE_OF, frozenset({"oral"}), SEM_ALL, "sachet"),
    "i.v. infusion": (frozenset({"infusion"}), SEM_ALL, frozenset({"IV"}), SEM_ALL, None),
    "effervescent": (frozenset({"effervescent"}), SEM_ALL, frozenset({"oral"}), SEM_ALL, None),
    "spray": (frozenset({"spray"}), SEM_ALL, frozenset(), SEM_ALL, None),
    "i.v. injection": (frozenset({"injection"}), SEM_ALL, frozenset({"IV"}), SEM_ALL, None),
    "film": (frozenset({"film"}), SEM_ALL, frozenset({"oral"}), SEM_ALL, None),
    "patch": (frozenset({"patch"}), SEM_ALL, frozenset({"transdermal"}), SEM_ALL, None),
    "lotion": (frozenset({"lotion"}), SEM_ALL, frozenset({"topical"}), SEM_ALL, None),
    "ear drops": (frozenset({"ear_drops"}), SEM_ALL, frozenset({"otic"}), SEM_ALL, None),
    "nasal drops": (frozenset({"nasal_drops"}), SEM_ALL, frozenset({"nasal"}), SEM_ALL, None),
    "powder": (frozenset({"powder"}), SEM_ALL, frozenset(), SEM_ALL, None),
    "i.m. i.v. injection": (frozenset({"injection"}), SEM_ALL, frozenset({"IM", "IV"}), SEM_ALL, None),
    "i.m. i.v. injection or infusion": (frozenset({"injection", "infusion"}), SEM_ALL, frozenset({"IM", "IV"}), SEM_ALL, None),
    "lozenges": (frozenset({"lozenge"}), SEM_ALL, frozenset({"oromucosal"}), SEM_ALL, None),
    "hair care": (frozenset({"hair_care"}), SEM_ALL, frozenset({"topical"}), SEM_ALL, None),
    "paint": (frozenset({"paint"}), SEM_ALL, frozenset({"topical"}), SEM_ALL, None),
    "shampoo": (frozenset({"shampoo"}), SEM_ALL, frozenset({"topical"}), SEM_ALL, None),
    "mouth wash & gargle": (frozenset({"mouthwash"}), SEM_ALL, frozenset({"oromucosal"}), SEM_ALL, None),
    "chewing gum": (frozenset({"chewing_gum"}), SEM_ALL, frozenset({"oromucosal"}), SEM_ALL, None),
}

# Trade-name tokens considered explicit enough to cross-check against the 'Drug Form' label
DB_NAME_FORM_TOKENS = {
    "susp": "suspension", "suspension": "suspension", "syrup": "syrup",
    "oint": "ointment", "ointment": "ointment", "cream": "cream", "gel": "gel",
    "infusion": "infusion", "suppository": "suppository", "suppositories": "suppository",
}
DB_NAME_ROUTE_TOKENS = {"im", "iv", "sc", "eye", "ear", "nasal", "oral", "vaginal", "rectal"}

RX_PREFIX_TOKENS = {"rx", "r/", "r", "rp", "r1", "ri"}
IDENTITY_MODIFIER_WORDS = {"vitamin", "vit", "omega", "co", "beta", "alpha"}
ARABIC_INDIC_MAP = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _norm_token(tok: str) -> str:
    return tok.lower().strip(".,;:()[]-").replace(".", "")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class StrengthSpec:
    raw: str
    values_mg_equiv: List[float] = field(default_factory=list)
    raw_numbers: List[float] = field(default_factory=list)
    unit: Optional[str] = None
    is_range: bool = False

    def to_dict(self):
        return asdict(self)


@dataclass
class ParsedMedicationText:
    raw_text: str
    normalized_text: str
    brand_query: str
    strength: Optional[StrengthSpec] = None
    dosage_form: Optional[str] = None            # single explicit form, else None
    form_candidates: List[str] = field(default_factory=list)  # all forms consistent with query evidence
    form_specificity: Optional[str] = None
    routes: List[str] = field(default_factory=list)
    route: Optional[str] = None                  # display string, e.g. "IV"
    package_type: Optional[str] = None
    subtype_tokens: List[str] = field(default_factory=list)
    is_rx_symbol_only: bool = False

    def to_dict(self):
        return asdict(self)


@dataclass
class NormalizedDrugRecord:
    trade_name: str
    raw_form_label: str
    forms: FrozenSet[str]
    form_semantics: str
    routes: FrozenSet[str]
    route_semantics: str
    package_type: Optional[str]
    form_source: str
    route_source: str
    package_source: str
    db_internal_conflicts: List[str] = field(default_factory=list)
    label_recognized: bool = True

    @property
    def canonical_form(self) -> Optional[str]:
        if len(self.forms) == 1:
            return next(iter(self.forms))
        if self.forms:
            joiner = "_or_" if self.form_semantics == SEM_ALL else "_one_of_"
            return joiner.join(sorted(self.forms))
        return None

    @property
    def route_display(self) -> Optional[str]:
        if not self.routes:
            return None
        joiner = "+" if self.route_semantics == SEM_ALL else "|"
        return joiner.join(sorted(self.routes))


# ---------------------------------------------------------------------------
# Units & strengths
# ---------------------------------------------------------------------------
def normalize_unit(u: Optional[str]) -> Optional[str]:
    if not u:
        return None
    ul = u.strip().lower().replace(".", "")
    if ul in {"mg", "مجم"}:
        return "mg"
    if ul in {"gm", "g", "جم"}:
        return "g"
    if ul in {"mcg", "ug", "µg"}:
        return "mcg"
    if ul in {"ml", "مل"}:
        return "ml"
    if ul == "%":
        return "%"
    if ul in {"iu", "u"}:
        return "iu"
    return ul


def _to_mg_equiv(val: float, unit: Optional[str]) -> float:
    u = normalize_unit(unit)
    if u == "g":
        return round(val * 1000.0, 4)
    if u == "mcg":
        return round(val / 1000.0, 6)
    return round(val, 4)


def parse_strength_from_text(text: str, allow_unitless_trailing: bool = False) -> Tuple[Optional[StrengthSpec], str]:
    """
    Extracts pharmaceutical strength without destroying compound names like '1,2,3',
    'Vitamin B 12', 'Vitamin D3', or 'Omega 3'. Returns (StrengthSpec or None, remaining text).
    """
    s = text.translate(ARABIC_INDIC_MAP)
    if re.search(r'\b1\s*,\s*2\s*,\s*3\b', s):
        return None, s

    # 0. Ranges with explicit unit: '250-500 mg', '7.5 - 15 mg'
    range_pat = re.compile(
        r'(?<![a-zA-Z\d])(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*(mg|gm|g|mcg|ml|%|iu)\b', re.IGNORECASE
    )
    m_rng = range_pat.search(s)
    if m_rng:
        u = normalize_unit(m_rng.group(3))
        v1, v2 = float(m_rng.group(1)), float(m_rng.group(2))
        lo, hi = min(v1, v2), max(v1, v2)
        spec = StrengthSpec(
            raw=m_rng.group(0).strip(), values_mg_equiv=[_to_mg_equiv(lo, u), _to_mg_equiv(hi, u)],
            raw_numbers=[lo, hi], unit=u, is_range=True,
        )
        return spec, (s[:m_rng.start()] + " " + s[m_rng.end():]).strip()

    # 1. Compound slash strengths: '50 Mg/1000 Mg', '50/1000', '457 Mg/5 Ml', '160/25'
    slash_pat = re.compile(
        r'(?<![a-zA-Z])(\d+(?:\.\d+)?)\s*(mg|gm|g|mcg|ml|%|iu)?\s*/\s*(\d+(?:\.\d+)?)\s*(mg|gm|g|mcg|ml|%|iu)?\b',
        re.IGNORECASE,
    )
    m_slash = slash_pat.search(s)
    if m_slash:
        v1 = float(m_slash.group(1))
        u1 = normalize_unit(m_slash.group(2))
        v2 = float(m_slash.group(3))
        u2 = normalize_unit(m_slash.group(4))
        primary_unit = u1 or u2
        mg_vals = [_to_mg_equiv(v1, u1 or primary_unit)]
        if u2 != "ml":
            mg_vals.append(_to_mg_equiv(v2, u2 or primary_unit))
        spec = StrengthSpec(raw=m_slash.group(0).strip(), values_mg_equiv=mg_vals, raw_numbers=[v1, v2], unit=primary_unit)
        return spec, (s[:m_slash.start()] + " " + s[m_slash.end():]).strip()

    # 2. Explicit unit strength: '200 Mg', '0.9%', '1 Gm'
    unit_pat = re.compile(r'(?<![a-zA-Z])(\d+(?:\.\d+)?)\s*(mg|gm|g|mcg|ml|%|iu|u)\b', re.IGNORECASE)
    m_unit = unit_pat.search(s)
    if m_unit:
        val = float(m_unit.group(1))
        u = normalize_unit(m_unit.group(2))
        spec = StrengthSpec(raw=m_unit.group(0).strip(), values_mg_equiv=[_to_mg_equiv(val, u)], raw_numbers=[val], unit=u)
        return spec, (s[:m_unit.start()] + " " + s[m_unit.end():]).strip()

    # 3. Optional unitless numeric strength on prescription lines ('Mobic 15 amp', 'Feburic 80')
    #    NEVER strip numbers attached to Vitamin / B12 / D3 / Omega 3.
    if allow_unitless_trailing:
        tokens = s.split()
        if len(tokens) >= 2:
            lower_toks = [t.lower().strip(".,()-") for t in tokens]
            has_identity_mod = any(t in IDENTITY_MODIFIER_WORDS for t in lower_toks) or bool(
                re.search(r'\b(?:vit(?:amin)?\s*[a-ekd]|b\s*12|b\s*6|d\s*3)\b', s, re.IGNORECASE)
            )
            if not has_identity_mod:
                for idx in range(1, len(tokens)):
                    tok_clean = tokens[idx].strip(".,()-")
                    if re.fullmatch(r'\d+(?:\.\d+)?', tok_clean):
                        val = float(tok_clean)
                        if val >= 2.5:
                            kept = tokens[:idx] + tokens[idx + 1:]
                            spec = StrengthSpec(raw=tok_clean, values_mg_equiv=[val], raw_numbers=[val], unit=None)
                            return spec, " ".join(kept)

    return None, s


def compare_strengths(query_str: Optional[StrengthSpec], db_str: Optional[StrengthSpec]) -> str:
    """COMPATIBLE | CONFLICT | PARTIAL_REQUIRES_REVIEW | UNSPECIFIED_IN_QUERY | UNSPECIFIED_IN_DB"""
    if query_str is None:
        return UNSPECIFIED_IN_QUERY
    if db_str is None:
        return UNSPECIFIED_IN_DB

    mass_units = {"mg", "g", "mcg"}
    if query_str.unit and db_str.unit:
        if (query_str.unit in mass_units) != (db_str.unit in mass_units) and query_str.unit != db_str.unit:
            return CONFLICT

    q_mg = query_str.values_mg_equiv
    d_mg = db_str.values_mg_equiv

    if query_str.is_range and q_mg and d_mg:
        lo, hi = q_mg[0], q_mg[-1]
        return PARTIAL if (lo - 0.05) <= d_mg[0] <= (hi + 0.05) else CONFLICT

    if q_mg and d_mg:
        if len(q_mg) == len(d_mg) and all(abs(a - b) <= 0.05 for a, b in zip(q_mg, d_mg)):
            return COMPATIBLE
        if query_str.unit is None and len(query_str.raw_numbers) == len(db_str.raw_numbers):
            if all(abs(a - b) <= 0.05 for a, b in zip(query_str.raw_numbers, db_str.raw_numbers)):
                return COMPATIBLE
        if len(query_str.raw_numbers) == 1 and len(db_str.raw_numbers) >= 1:
            if abs(query_str.raw_numbers[0] - db_str.raw_numbers[0]) <= 0.05 and (
                query_str.unit is None or query_str.unit == db_str.unit
            ):
                return COMPATIBLE
    return CONFLICT


# ---------------------------------------------------------------------------
# Form / route / package compatibility
# ---------------------------------------------------------------------------
def compare_forms(parsed: "ParsedMedicationText", rec: NormalizedDrugRecord) -> str:
    q = frozenset(parsed.form_candidates)
    if not q:
        return UNSPECIFIED_IN_QUERY
    if not rec.forms:
        return UNSPECIFIED_IN_DB
    inter = q & rec.forms
    if not inter:
        return CONFLICT
    if parsed.form_specificity == SPEC_EXPLICIT and len(q) == 1:
        if rec.form_semantics == SEM_ALL and q <= rec.forms:
            return COMPATIBLE
        if rec.form_semantics == SEM_ONE_OF and rec.forms == q:
            return COMPATIBLE
    return PARTIAL


def compare_routes(parsed: "ParsedMedicationText", rec: NormalizedDrugRecord) -> str:
    q = frozenset(parsed.routes)
    if not q:
        return UNSPECIFIED_IN_QUERY
    if not rec.routes:
        return UNSPECIFIED_IN_DB
    if not (q & rec.routes):
        return CONFLICT
    if rec.route_semantics == SEM_ALL and q <= rec.routes:
        return COMPATIBLE
    if rec.route_semantics == SEM_ONE_OF and rec.routes == q:
        return COMPATIBLE
    return PARTIAL


def compare_packages(parsed: "ParsedMedicationText", rec: NormalizedDrugRecord) -> str:
    if not parsed.package_type:
        return UNSPECIFIED_IN_QUERY
    if not rec.package_type:
        return UNSPECIFIED_IN_DB
    return COMPATIBLE if parsed.package_type == rec.package_type else CONFLICT


# Backward-compatible helpers -------------------------------------------------
def parse_db_form(raw_form: str) -> Tuple[Optional[str], Optional[str]]:
    rec = normalize_db_record("", raw_form)
    return rec.canonical_form, rec.route_display


def are_forms_compatible(query_form: Optional[str], db_form: Optional[str]) -> str:
    """Strict single-value comparison (no family grouping)."""
    if not query_form:
        return UNSPECIFIED_IN_QUERY
    if not db_form:
        return UNSPECIFIED_IN_DB
    return COMPATIBLE if query_form == db_form else CONFLICT


# ---------------------------------------------------------------------------
# Database record normalization (traceable, never modifies the CSV)
# ---------------------------------------------------------------------------
def normalize_db_record(trade_name: str, raw_form: str) -> NormalizedDrugRecord:
    label = (raw_form or "").strip()
    key = label.lower()
    conflicts: List[str] = []
    if key in DB_FORM_LABELS:
        forms, f_sem, routes, r_sem, pkg = DB_FORM_LABELS[key]
        recognized = True
    else:
        forms, f_sem, routes, r_sem, pkg = frozenset(), SEM_ALL, frozenset(), SEM_ALL, None
        recognized = key in {"", "nan", "-"}
        if key not in {"", "nan", "-"}:
            conflicts.append(f"UNRECOGNIZED_FORM_LABEL:{label}")
    form_src = "drug_form_label" if forms else "unavailable"
    route_src = "drug_form_label" if routes else "unavailable"
    pkg_src = "drug_form_label" if pkg else "unavailable"

    name_tokens = [_norm_token(t) for t in re.split(r'[\s/]+', trade_name or "") if t.strip()]

    # Packaging tokens in trade name
    name_pkgs = {PACKAGE_ALIASES[t] for t in name_tokens if t in PACKAGE_ALIASES}
    if len(name_pkgs) == 1:
        np_ = next(iter(name_pkgs))
        if pkg and pkg != np_:
            conflicts.append(f"PACKAGE_LABEL_VS_NAME:{pkg}!={np_}")
            pkg, pkg_src = None, "conflicting"
        elif not pkg:
            pkg, pkg_src = np_, "trade_name_token"
    elif len(name_pkgs) > 1:
        conflicts.append("MULTIPLE_PACKAGE_TOKENS_IN_NAME")

    # Route tokens in trade name
    name_routes = {ROUTE_ALIASES[t] for t in name_tokens if t in DB_NAME_ROUTE_TOKENS and t in ROUTE_ALIASES}
    if name_routes:
        if routes:
            if not name_routes <= routes:
                conflicts.append(f"ROUTE_LABEL_VS_NAME:{sorted(routes)}!={sorted(name_routes)}")
                routes, route_src = frozenset(), "conflicting"
        else:
            routes, r_sem, route_src = frozenset(name_routes), SEM_ALL, "trade_name_token"

    # Form tokens in trade name
    name_forms = {DB_NAME_FORM_TOKENS[t] for t in name_tokens if t in DB_NAME_FORM_TOKENS}
    if name_forms:
        if forms:
            if not name_forms <= forms:
                conflicts.append(f"FORM_LABEL_VS_NAME:{sorted(forms)}!={sorted(name_forms)}")
                forms, form_src = frozenset(), "conflicting"
        else:
            forms, f_sem, form_src = frozenset(name_forms), SEM_ALL, "trade_name_token"

    return NormalizedDrugRecord(
        trade_name=trade_name, raw_form_label=label, forms=frozenset(forms), form_semantics=f_sem,
        routes=frozenset(routes), route_semantics=r_sem, package_type=pkg,
        form_source=form_src, route_source=route_src, package_source=pkg_src,
        db_internal_conflicts=conflicts, label_recognized=recognized,
    )


def strip_attribute_tokens_for_brand_key(text: str) -> str:
    """Removes explicit form/route/package tokens from a DB trade name base for brand-key matching."""
    kept = []
    for tok in text.split():
        t = _norm_token(tok)
        if t in PACKAGE_ALIASES or t in DB_NAME_FORM_TOKENS or (t in DB_NAME_ROUTE_TOKENS and t in ROUTE_ALIASES):
            continue
        kept.append(tok)
    return " ".join(kept) if kept else text


# ---------------------------------------------------------------------------
# Subtype tokens
# ---------------------------------------------------------------------------
def extract_subtype_tokens(text: str) -> List[str]:
    """
    Extracts distinguishing vitamin / combination / suffix markers used to prevent
    dangerous substitutions such as 'Vitamin B 12' -> 'Vitamin A'.
    """
    s = text.lower().translate(ARABIC_INDIC_MAP)
    subtypes: List[str] = []
    s_norm = re.sub(r'\b([bde])\s+(\d+)\b', r'\1\2', s)
    subtypes.extend(re.findall(r'\b(?:vitamin|vit)\s+([a-ek]\d*)\b', s_norm))
    for tok in re.findall(r'\b(b12|b6|b1|d3|k2|extra|plus|forte|compos|co)\b', s_norm):
        if tok not in subtypes:
            subtypes.append(tok)
    words = re.findall(r'[a-z0-9]+', s_norm)
    if len(words) >= 2 and len(words[-1]) == 1 and words[-1].isalpha():
        if words[-1] not in subtypes:
            subtypes.append(f"suffix_{words[-1]}")
    return subtypes


# ---------------------------------------------------------------------------
# Query parsing
# ---------------------------------------------------------------------------
def parse_prescription_query(raw_query: str) -> ParsedMedicationText:
    """
    Parses OCR or search text into separate brand / strength / dosage form / route / package fields
    without losing distinguishing letters, digits, or subtype tokens.
    """
    raw = (raw_query or "").strip()
    if not raw:
        return ParsedMedicationText(raw_text="", normalized_text="", brand_query="")

    s = raw.translate(ARABIC_INDIC_MAP)
    is_123 = bool(re.search(r'1\s*,\s*2\s*,\s*3', s))
    s_clean = re.sub(r'[\:\;\_\(\)\[\]\"\'\#\*]+', ' ', s)
    if not is_123:
        s_clean = s_clean.replace(",", " ")
    s_clean = re.sub(r'\s+', ' ', s_clean).strip()

    tokens = s_clean.split()
    if len(tokens) == 1 and tokens[0].lower().rstrip("/.") in RX_PREFIX_TOKENS:
        return ParsedMedicationText(raw_text=raw, normalized_text=tokens[0].lower(), brand_query="", is_rx_symbol_only=True)
    while tokens and tokens[0].lower().rstrip("/.") in RX_PREFIX_TOKENS:
        tokens.pop(0)
    working = " ".join(tokens).strip()
    if not working:
        return ParsedMedicationText(raw_text=raw, normalized_text="", brand_query="", is_rx_symbol_only=True)

    explicit_form: Optional[str] = None
    generic_drops = False
    package: Optional[str] = None
    routes = set()

    # Specific drops phrases first
    w_low = working.lower()
    for phrase, form in DROPS_PHRASES:
        if phrase in w_low:
            explicit_form = form
            working = re.sub(re.escape(phrase), " ", working, flags=re.IGNORECASE)
            break

    rem_tokens = []
    for tok in working.split():
        t = _norm_token(tok)
        if not t:
            continue
        if t in ROUTE_ALIASES:
            routes.add(ROUTE_ALIASES[t])
            continue
        if t in PACKAGE_ALIASES:
            if package is None:
                package = PACKAGE_ALIASES[t]
            continue
        if t in GENERIC_DROPS_ALIASES:
            generic_drops = True
            continue
        if t in FORM_ALIASES:
            if explicit_form is None:
                explicit_form = FORM_ALIASES[t]
            continue
        rem_tokens.append(tok)
    working_no_attr = " ".join(rem_tokens).strip()

    # Resolve generic drops with route evidence: "drops" + "eye" => eye drops
    if explicit_form is None and generic_drops:
        route_to_drops = {"ophthalmic": "eye_drops", "otic": "ear_drops", "nasal": "nasal_drops", "oral": "oral_drops"}
        mapped = {route_to_drops[r] for r in routes if r in route_to_drops}
        if len(mapped) == 1:
            explicit_form = next(iter(mapped))
            generic_drops = False

    if explicit_form:
        form_candidates = [explicit_form]
        specificity = SPEC_EXPLICIT
        routes |= set(FORM_INHERENT_ROUTES.get(explicit_form, frozenset()))
    elif generic_drops:
        form_candidates = sorted(ALL_DROPS_FORMS)
        specificity = SPEC_GENERIC
    elif package:
        form_candidates = sorted(PACKAGE_IMPLIED_FORMS.get(package, frozenset()))
        specificity = SPEC_PACKAGE_IMPLIED if form_candidates else None
    else:
        form_candidates, specificity = [], None

    strength_spec, working_brand = parse_strength_from_text(working_no_attr, allow_unitless_trailing=True)

    if is_123:
        brand_q = re.sub(r'\s*,\s*', ',', working_brand.lower())
    else:
        brand_q = re.sub(r'[\-\.\/]+', ' ', working_brand.lower())
    brand_q = " ".join(brand_q.split())

    norm_full = " ".join(s_clean.lower().split())
    routes_sorted = sorted(routes)
    return ParsedMedicationText(
        raw_text=raw,
        normalized_text=norm_full,
        brand_query=brand_q,
        strength=strength_spec,
        dosage_form=explicit_form,
        form_candidates=form_candidates,
        form_specificity=specificity,
        routes=routes_sorted,
        route="+".join(routes_sorted) if routes_sorted else None,
        package_type=package,
        subtype_tokens=extract_subtype_tokens(brand_q),
        is_rx_symbol_only=False,
    )
