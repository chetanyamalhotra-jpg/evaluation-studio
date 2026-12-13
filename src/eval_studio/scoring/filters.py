"""FilterEnsemble post-processing protocols, built-in filters, and OLMES formatting helpers."""

from __future__ import annotations

import inspect
import math
import re
import string
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Protocol, runtime_checkable

from eval_studio.core.registry import get_registry
from eval_studio.core.schema import (
    EvalResponse,
    FilterConfig,
    FilterEnsembleSpec,
    MultipleChoiceFormat,
)


@runtime_checkable
class Filter(Protocol):
    """Stateful or stateless response post-processing step."""

    name: str

    def apply(self, responses: Sequence[str]) -> list[str]:
        """Transform raw or intermediate response strings."""
        ...


class MultiChoiceRegexFilter:
    """Regex extractor that sorts choice alternatives longest-first to avoid prefix shadowing."""

    name: str = "multi_choice_regex"

    def __init__(
        self,
        choices: Sequence[str],
        *,
        fallback: str = "[invalid]",
        ignore_case: bool = False,
        word_boundary: bool = False,
    ) -> None:
        self.choices = [c for c in choices if c != ""]
        self.fallback = fallback
        self.ignore_case = ignore_case
        self.word_boundary = word_boundary
        sorted_choices = sorted(dict.fromkeys(self.choices), key=len, reverse=True)
        if word_boundary:
            parts = [rf"(?<!\w){re.escape(c)}(?!\w)" for c in sorted_choices]
        else:
            parts = [re.escape(c) for c in sorted_choices]
        escaped = "|".join(parts)
        flags = re.IGNORECASE if ignore_case else 0
        self._pattern = re.compile(escaped, flags=flags) if escaped else None

    def apply(self, responses: Sequence[str]) -> list[str]:
        if self._pattern is None:
            return [self.fallback for _ in responses]
        extracted: list[str] = []
        for text in responses:
            match = self._pattern.search(text)
            extracted.append(match.group(0) if match else self.fallback)
        return extracted


class RegexFilter:
    """General regex extractor returning the requested capture group or fallback."""

    name: str = "regex"

    def __init__(
        self,
        pattern: str,
        *,
        group: int = 0,
        fallback: str = "[invalid]",
        flags: int = 0,
    ) -> None:
        if not pattern:
            raise ValueError("RegexFilter pattern must be non-empty.")
        self.pattern = pattern
        self.group = group
        self.fallback = fallback
        self.flags = flags
        self._compiled = re.compile(pattern, flags=flags)

    def apply(self, responses: Sequence[str]) -> list[str]:
        extracted: list[str] = []
        for text in responses:
            match = self._compiled.search(text)
            if match is None:
                extracted.append(self.fallback)
                continue
            captured = match.group(self.group)
            extracted.append(captured if captured is not None else self.fallback)
        return extracted


class TakeFirstFilter:
    """Select only the first response from a repeated generation list."""

    name: str = "take_first"

    def __init__(self, *, fallback: str | None = None) -> None:
        self.fallback = fallback

    def apply(self, responses: Sequence[str]) -> list[str]:
        if responses:
            return [responses[0]]
        return [self.fallback] if self.fallback is not None else []


class TakeFirstKFilter:
    """Select up to the first `k` responses from a repeated generation list."""

    name: str = "take_first_k"

    def __init__(self, k: int = 1) -> None:
        if k < 1:
            raise ValueError("k must be >= 1.")
        self.k = k

    def apply(self, responses: Sequence[str]) -> list[str]:
        return list(responses[: self.k])


class MajorityVoteFilter:
    """Aggregate repeated responses by deterministic majority vote (first-seen tie-break)."""

    name: str = "majority_vote"

    def __init__(
        self,
        *,
        ignore_values: Sequence[str] = ("[invalid]", ""),
        fallback: str = "[invalid]",
        normalize: bool = False,
    ) -> None:
        self.ignore_values = tuple(ignore_values)
        self.fallback = fallback
        self.normalize = normalize

    def _canonicalize(self, value: str) -> str:
        return unicodedata.normalize("NFC", value.strip()).casefold()

    def apply(self, responses: Sequence[str]) -> list[str]:
        ignored = (
            frozenset(self._canonicalize(v) for v in self.ignore_values)
            if self.normalize
            else frozenset(self.ignore_values)
        )
        counts: Counter[str] = Counter()
        first_surface: dict[str, str] = {}
        for resp in responses:
            key = self._canonicalize(resp) if self.normalize else resp
            if key in ignored:
                continue
            if key not in first_surface:
                first_surface[key] = resp
            counts[key] += 1
        if not counts:
            return [self.fallback]
        winner_key = counts.most_common(1)[0][0]
        return [first_surface[winner_key]]


def strip_thinking_trace(
    text: str | None,
    think_end_token: str,
    *,
    empty_fallback: str = "",
    strip_whitespace: bool = True,
    allow_unclosed: bool = False,
) -> tuple[str, str | None, bool]:
    """Strip reasoning trace up to and including the last `think_end_token`.

    Returns `(cleaned_answer, reasoning_trace, thinking_truncated)`.
    """
    if not think_end_token:
        raise ValueError("think_end_token must be non-empty.")
    if text is None:
        return (empty_fallback, None, False)
    idx = text.rfind(think_end_token)
    if idx != -1:
        trace = text[:idx]
        answer = text[idx + len(think_end_token) :]
        return (answer.strip() if strip_whitespace else answer, trace, False)
    if allow_unclosed:
        return (empty_fallback, text, True)
    return (text.strip() if strip_whitespace else text, None, False)


class ThinkStripFilter:
    """Filter that strips reasoning traces up to the final `think_end_token`."""

    name: str = "think_strip"

    def __init__(
        self,
        think_end_token: str = "</think>",
        *,
        strip_whitespace: bool = True,
        empty_fallback: str = "",
        allow_unclosed: bool = False,
    ) -> None:
        if not think_end_token:
            raise ValueError("think_end_token must be non-empty.")
        self.think_end_token = think_end_token
        self.strip_whitespace = strip_whitespace
        self.empty_fallback = empty_fallback
        self.allow_unclosed = allow_unclosed

    def apply(self, responses: Sequence[str]) -> list[str]:
        cleaned: list[str] = []
        for resp in responses:
            answer, _, _ = strip_thinking_trace(
                resp,
                self.think_end_token,
                empty_fallback=self.empty_fallback,
                strip_whitespace=self.strip_whitespace,
                allow_unclosed=self.allow_unclosed,
            )
            cleaned.append(answer)
        return cleaned


_UNICODE_DASH_CHARS: tuple[str, ...] = (
    "\u2010",
    "\u2011",
    "\u2012",
    "\u2013",
    "\u2014",
    "\u2015",
    "\u2212",
    "\ufe58",
    "\ufe63",
    "\uff0d",
)
_UNICODE_DASH_TABLE = str.maketrans({ch: "-" for ch in _UNICODE_DASH_CHARS})
_NUMERIC_RANGE_DASH_RE = re.compile(r"(?<=\d)\s*-\s*(?=\d)")

DEFAULT_CLINICAL_UNITS: tuple[str, ...] = (
    "beats per minute",
    "beats/min",
    "bpm",
    "mmhg",
    "mm hg",
    "mg/dl",
    "mg/l",
    "g/dl",
    "ng/ml",
    "pg/ml",
    "ug/dl",
    "µg/dl",
    "\u03bcg/dl",
    "mmol/l",
    "meq/l",
    "iu/l",
    "u/l",
    "kpa",
    "%",
    "kg",
    "mg",
    "mcg",
    "µg",
    "\u03bcg",
    "ml",
    "l",
    "cm",
    "mm",
    "°c",
    "°f",
    "years",
    "yrs",
    "hours",
    "hrs",
    "days",
    "sec",
)

DEFAULT_BOILERPLATE_SUFFIXES: tuple[str, ...] = ()

_CLINICAL_UNIT_SPECS: dict[str, tuple[str, str, Decimal]] = {
    # Mass (canonical: mcg)
    "kg": ("mass", "mcg", Decimal("1000000000")),
    "g": ("mass", "mcg", Decimal("1000000")),
    "mg": ("mass", "mcg", Decimal("1000")),
    "mcg": ("mass", "mcg", Decimal("1")),
    "ug": ("mass", "mcg", Decimal("1")),
    "\u00b5g": ("mass", "mcg", Decimal("1")),
    "\u03bcg": ("mass", "mcg", Decimal("1")),
    # Volume (canonical: ml)
    "l": ("volume", "ml", Decimal("1000")),
    "ml": ("volume", "ml", Decimal("1")),
    # Molar concentration (canonical: mmol/l)
    "mmol/l": ("molar_conc", "mmol/l", Decimal("1")),
    # Mass concentration (canonical: mg/dl)
    "mg/dl": ("mass_conc", "mg/dl", Decimal("1")),
    "mg/l": ("mass_conc", "mg/dl", Decimal("0.1")),
    "g/dl": ("mass_conc", "mg/dl", Decimal("1000")),
    "ug/dl": ("mass_conc", "mg/dl", Decimal("0.001")),
    "\u00b5g/dl": ("mass_conc", "mg/dl", Decimal("0.001")),
    "\u03bcg/dl": ("mass_conc", "mg/dl", Decimal("0.001")),
    "ng/ml": ("mass_conc", "mg/dl", Decimal("0.0001")),
    "pg/ml": ("mass_conc", "mg/dl", Decimal("0.0000001")),
    # Electrolyte / enzyme / IU
    "meq/l": ("electrolyte_conc", "meq/l", Decimal("1")),
    "u/l": ("enzyme_activity", "u/l", Decimal("1")),
    "iu/l": ("enzyme_activity", "u/l", Decimal("1")),
    "iu": ("intl_unit", "iu", Decimal("1")),
    # Physiological rate & pressure
    "bpm": ("heart_rate", "bpm", Decimal("1")),
    "beats/min": ("heart_rate", "bpm", Decimal("1")),
    "beats per minute": ("heart_rate", "bpm", Decimal("1")),
    "mmhg": ("pressure", "mmhg", Decimal("1")),
    "mm hg": ("pressure", "mmhg", Decimal("1")),
    # Percentage
    "%": ("percent", "%", Decimal("1")),
}

_BENIGN_PHYSIOLOGICAL_UNITS: frozenset[str] = frozenset({"bpm", "mmhg"})

_SORTED_KNOWN_UNITS = sorted(_CLINICAL_UNIT_SPECS.keys(), key=len, reverse=True)
_KNOWN_UNIT_ALT = "|".join(re.escape(u) for u in _SORTED_KNOWN_UNITS)
_QUANTITY_RE = re.compile(
    rf"^\s*(?P<v1>[+-]?(?:\d+(?:\.\d+)?|\.\d+))"
    rf"(?:\s*(?P<sep>[-/])\s*(?P<v2>[+-]?(?:\d+(?:\.\d+)?|\.\d+)))?"
    rf"(?:\s*(?P<unit>{_KNOWN_UNIT_ALT}))?\s*$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class ClinicalQuantity:
    """Parsed scalar, range, or ratio clinical quantity with canonical SI unit."""

    kind: str
    low: Decimal
    high: Decimal | None
    dimension: str | None
    canonical_unit: str | None


def _format_decimal(val: Decimal) -> str:
    norm = val.normalize()
    if norm == 0:
        return "0"
    rendered = format(norm, "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return rendered


def parse_clinical_quantity(text: str) -> ClinicalQuantity | None:
    """Parse a scalar, range (60-100), or ratio (120/80) with optional clinical unit."""
    cleaned = unicodedata.normalize("NFC", text).translate(_UNICODE_DASH_TABLE).strip()
    cleaned = cleaned.rstrip(".,;:!?").strip()
    match = _QUANTITY_RE.fullmatch(cleaned)
    if match is None:
        return None
    try:
        v1 = Decimal(match.group("v1"))
        v2_raw = match.group("v2")
        v2 = Decimal(v2_raw) if v2_raw is not None else None
    except InvalidOperation:
        return None
    sep = match.group("sep")
    kind = "range" if sep == "-" else ("ratio" if sep == "/" else "scalar")
    unit_raw = match.group("unit")
    if unit_raw is None:
        return ClinicalQuantity(
            kind=kind,
            low=v1,
            high=v2,
            dimension=None,
            canonical_unit=None,
        )
    spec = _CLINICAL_UNIT_SPECS.get(unit_raw.casefold())
    if spec is None:
        return None
    dimension, canonical_unit, factor = spec
    return ClinicalQuantity(
        kind=kind,
        low=v1 * factor,
        high=(v2 * factor) if v2 is not None else None,
        dimension=dimension,
        canonical_unit=canonical_unit,
    )


def normalize_clinical_text(
    text: str,
    *,
    boilerplate_suffixes: Sequence[str] = (),
    strip_trailing_punct: bool = True,
    lowercase: bool = True,
) -> str:
    """Normalize dashes, range spacing, punctuation, and canonical SI clinical units."""
    s = unicodedata.normalize("NFC", text).translate(_UNICODE_DASH_TABLE).strip()
    s = _NUMERIC_RANGE_DASH_RE.sub("-", s)
    if strip_trailing_punct:
        s = s.rstrip(".,;:!?").strip()
    if boilerplate_suffixes:
        sorted_suffixes = sorted(
            {suf.strip() for suf in boilerplate_suffixes if suf.strip()},
            key=len,
            reverse=True,
        )
        if sorted_suffixes:
            alt = "|".join(re.escape(suf) for suf in sorted_suffixes)
            s = re.sub(
                rf"(?:^|[\s,;:])\b(?:{alt})\s*$",
                "",
                s,
                flags=re.IGNORECASE,
            ).strip()
            if strip_trailing_punct:
                s = s.rstrip(".,;:!?").strip()
    qty = parse_clinical_quantity(s)
    if qty is not None:
        if qty.kind == "range" and qty.high is not None:
            num_part = f"{_format_decimal(qty.low)}-{_format_decimal(qty.high)}"
        elif qty.kind == "ratio" and qty.high is not None:
            num_part = f"{_format_decimal(qty.low)}/{_format_decimal(qty.high)}"
        else:
            num_part = _format_decimal(qty.low)
        if qty.canonical_unit is not None:
            return f"{num_part} {qty.canonical_unit}"
        return num_part
    s = " ".join(s.split())
    return s.casefold() if lowercase else s


def clinical_quantities_match(
    prediction: str,
    reference: str,
    *,
    allow_unitless_reference: bool = False,
    boilerplate_suffixes: Sequence[str] = (),
) -> bool:
    """Compare clinical prediction and reference with strict dimension & SI unit safety."""
    norm_pred = normalize_clinical_text(
        prediction,
        boilerplate_suffixes=boilerplate_suffixes,
    )
    norm_ref = normalize_clinical_text(
        reference,
        boilerplate_suffixes=boilerplate_suffixes,
    )
    if norm_pred == norm_ref:
        return True

    q_pred = parse_clinical_quantity(norm_pred)
    q_ref = parse_clinical_quantity(norm_ref)
    if q_pred is None or q_ref is None or q_pred.kind != q_ref.kind:
        return False

    if q_ref.dimension is not None:
        if q_pred.dimension != q_ref.dimension:
            return False
    elif q_pred.dimension is not None and not (
        allow_unitless_reference
        and q_pred.canonical_unit in _BENIGN_PHYSIOLOGICAL_UNITS
    ):
        return False

    return q_pred.low == q_ref.low and q_pred.high == q_ref.high


class UnicodeDashNormalizeFilter:
    """Normalize Unicode dashes to ASCII hyphen and tighten numeric range spacing."""

    name: str = "unicode_dash_normalize"
    symmetric_target: bool = True

    def __init__(self, *, normalize_range_spacing: bool = True) -> None:
        self.normalize_range_spacing = normalize_range_spacing

    def apply(self, responses: Sequence[str]) -> list[str]:
        normalized: list[str] = []
        for text in responses:
            s = unicodedata.normalize("NFC", text).translate(_UNICODE_DASH_TABLE)
            if self.normalize_range_spacing:
                s = _NUMERIC_RANGE_DASH_RE.sub("-", s)
            normalized.append(s)
        return normalized


class ClinicalUnitStripFilter:
    """Strip numeric-anchored clinical units, boilerplate suffixes, and trailing punctuation."""

    name: str = "clinical_unit_strip"
    symmetric_target: bool = True

    def __init__(
        self,
        *,
        units: Sequence[str] | None = None,
        boilerplate_suffixes: Sequence[str] | None = None,
        strip_trailing_punct: bool = True,
        lowercase: bool = False,
    ) -> None:
        unit_list = tuple(DEFAULT_CLINICAL_UNITS if units is None else units)
        suffix_list = tuple(
            DEFAULT_BOILERPLATE_SUFFIXES
            if boilerplate_suffixes is None
            else boilerplate_suffixes
        )
        self.units = unit_list
        self.boilerplate_suffixes = suffix_list
        self.strip_trailing_punct = strip_trailing_punct
        self.lowercase = lowercase

        sorted_units = sorted(
            {u.strip() for u in unit_list if u.strip()},
            key=len,
            reverse=True,
        )
        if sorted_units:
            unit_alt = "|".join(re.escape(u) for u in sorted_units)
            self._unit_pattern: re.Pattern[str] | None = re.compile(
                rf"(?<=[\d%°])\s*(?:{unit_alt})(?![A-Za-z0-9_/])",
                flags=re.IGNORECASE,
            )
        else:
            self._unit_pattern = None

        sorted_suffixes = sorted(
            {s.strip() for s in suffix_list if s.strip()},
            key=len,
            reverse=True,
        )
        if sorted_suffixes:
            suffix_alt = "|".join(re.escape(s) for s in sorted_suffixes)
            self._suffix_pattern: re.Pattern[str] | None = re.compile(
                rf"(?:^|[\s,;:])\b(?:{suffix_alt})\s*$",
                flags=re.IGNORECASE,
            )
        else:
            self._suffix_pattern = None

    def apply(self, responses: Sequence[str]) -> list[str]:
        cleaned: list[str] = []
        for text in responses:
            s = unicodedata.normalize("NFC", text).strip()
            if self.strip_trailing_punct:
                s = s.rstrip(".,;:!?").strip()
            if self._unit_pattern is not None:
                s = self._unit_pattern.sub("", s)
            if self._suffix_pattern is not None:
                s = self._suffix_pattern.sub("", s)
            if self.strip_trailing_punct:
                s = s.rstrip(".,;:!?").strip()
            s = " ".join(s.split())
            if self.lowercase:
                s = s.casefold()
            cleaned.append(s)
        return cleaned


class ClinicalNormalizeFilter:
    """Unit-aware clinical normalization preset (dashes, SI units, punctuation, casefold)."""

    name: str = "clinical_normalize"
    symmetric_target: bool = True

    def __init__(
        self,
        *,
        allow_unitless_reference: bool = False,
        boilerplate_suffixes: Sequence[str] | None = None,
        strip_trailing_punct: bool = True,
        lowercase: bool = True,
    ) -> None:
        self.allow_unitless_reference = allow_unitless_reference
        self.boilerplate_suffixes = tuple(boilerplate_suffixes or ())
        self.strip_trailing_punct = strip_trailing_punct
        self.lowercase = lowercase

    def apply(self, responses: Sequence[str]) -> list[str]:
        return [
            normalize_clinical_text(
                item,
                boilerplate_suffixes=self.boilerplate_suffixes,
                strip_trailing_punct=self.strip_trailing_punct,
                lowercase=self.lowercase,
            )
            for item in responses
        ]


def build_filter(config: FilterConfig, *, choices: Sequence[str] | None = None) -> Filter:
    """Instantiate a registered filter from a `FilterConfig`, injecting per-sample choices."""
    registry = get_registry("eval_studio.filters")
    factory: Any = registry.get(config.name)
    kwargs: dict[str, Any] = dict(config.params)
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        sig = None
    if (
        sig is not None
        and choices is not None
        and "choices" not in kwargs
        and "choices" in sig.parameters
    ):
        kwargs["choices"] = list(choices)
    flt: Filter = factory(**kwargs)
    return flt


class FilterEnsemble:
    """Executes an ordered sequence of Filter steps over shared raw responses."""

    def __init__(self, name: str, filters: Sequence[Filter]) -> None:
        self.name = name
        self.filters = list(filters)

    @classmethod
    def from_spec(
        cls,
        spec: FilterEnsembleSpec,
        *,
        choices: Sequence[str] | None = None,
    ) -> FilterEnsemble:
        """Build a FilterEnsemble from a declarative FilterEnsembleSpec."""
        built = [build_filter(step, choices=choices) for step in spec.steps]
        return cls(name=spec.name, filters=built)

    def apply(self, responses: Sequence[str]) -> list[str]:
        current = list(responses)
        for step in self.filters:
            current = step.apply(current)
        return current


def apply_filter_ensembles(
    raw_responses: Sequence[str | EvalResponse],
    ensembles: Sequence[FilterEnsemble | FilterEnsembleSpec],
    *,
    choices: Sequence[str] | None = None,
    default_name: str = "none",
) -> dict[str, list[str]]:
    """Run multiple independent filter pipelines over shared raw responses."""
    raw_texts: list[str] = [
        r if isinstance(r, str) else (r.text if r.text is not None else "")
        for r in raw_responses
    ]
    if not ensembles:
        return {default_name: list(raw_texts)}

    outputs: dict[str, list[str]] = {}
    for entry in ensembles:
        ensemble = (
            entry
            if isinstance(entry, FilterEnsemble)
            else FilterEnsemble.from_spec(entry, choices=choices)
        )
        if ensemble.name in outputs:
            raise ValueError(f"Duplicate FilterEnsemble name '{ensemble.name}'.")
        outputs[ensemble.name] = ensemble.apply(list(raw_texts))
    return outputs


# --- OLMES Cloze + Multiple Choice Format (MCF) Dual-Format Helpers ---


@dataclass(frozen=True)
class OLMESPromptBundle:
    """Rendered OLMES prompt context and candidate continuations."""

    format: MultipleChoiceFormat
    context: str
    continuations: list[str]
    labels: list[str]


@dataclass(frozen=True)
class OLMESDualResult:
    """Outcome of dual OLMES Cloze vs. MCF evaluation."""

    cloze_score: float
    mcf_score: float
    selected_format: MultipleChoiceFormat
    best_score: float
    delta_mcf_minus_cloze: float


def olmes_mcf_labels(
    n_choices: int,
    *,
    labels: Sequence[str] | None = None,
) -> list[str]:
    """Return canonical OLMES option labels (`['A', 'B', ...]`) for `n_choices`."""
    if n_choices <= 0:
        raise ValueError("choices must be non-empty.")
    if labels is None:
        if n_choices > len(string.ascii_uppercase):
            raise ValueError(
                f"Default OLMES labels support up to {len(string.ascii_uppercase)} choices."
            )
        return list(string.ascii_uppercase[:n_choices])
    used = list(labels)
    if len(used) < n_choices:
        raise ValueError("Provided option labels fewer than number of choices.")
    return used[:n_choices]


def format_olmes_mcf_prompt(
    question: str,
    choices: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
    answer_prefix: str = "Answer:",
    separator: str = "\n",
) -> OLMESPromptBundle:
    """Format an OLMES Multiple-Choice Format (MCF) prompt with `'\\n A'` leading space."""
    used_labels = olmes_mcf_labels(len(choices), labels=labels)
    option_lines = [
        f" {label}. {choice}"
        for label, choice in zip(used_labels, choices, strict=True)
    ]
    options_block = separator.join(option_lines)
    parts = [question.rstrip(), options_block]
    if answer_prefix:
        parts.append(answer_prefix)
    context = separator.join(parts)
    continuations = [f" {label}" for label in used_labels]
    return OLMESPromptBundle(
        format=MultipleChoiceFormat.MCF,
        context=context,
        continuations=continuations,
        labels=used_labels,
    )


def format_olmes_cloze_prompt(
    question: str,
    choices: Sequence[str],
    *,
    answer_prefix: str = "Answer:",
) -> OLMESPromptBundle:
    """Format an OLMES Cloze prompt where candidate continuations carry a leading space."""
    if not choices:
        raise ValueError("choices must be non-empty.")
    context = f"{question.rstrip()}\n{answer_prefix}" if answer_prefix else question.rstrip()
    continuations = [f" {choice}" for choice in choices]
    return OLMESPromptBundle(
        format=MultipleChoiceFormat.CLOZE,
        context=context,
        continuations=continuations,
        labels=[],
    )


def build_olmes_dual_prompts(
    question: str,
    choices: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
    answer_prefix: str = "Answer:",
) -> dict[str, OLMESPromptBundle]:
    """Build both Cloze and MCF OLMES prompt bundles for dual evaluation."""
    return {
        "cloze": format_olmes_cloze_prompt(question, choices, answer_prefix=answer_prefix),
        "mcf": format_olmes_mcf_prompt(
            question,
            choices,
            labels=labels,
            answer_prefix=answer_prefix,
        ),
    }


def select_olmes_best_format(cloze_score: float, mcf_score: float) -> OLMESDualResult:
    """Select the higher-scoring OLMES format while preserving both format scores."""
    if math.isnan(cloze_score) or math.isnan(mcf_score):
        raise ValueError("OLMES format scores must not be NaN.")
    selected = (
        MultipleChoiceFormat.CLOZE if cloze_score >= mcf_score else MultipleChoiceFormat.MCF
    )
    return OLMESDualResult(
        cloze_score=float(cloze_score),
        mcf_score=float(mcf_score),
        selected_format=selected,
        best_score=float(max(cloze_score, mcf_score)),
        delta_mcf_minus_cloze=float(mcf_score - cloze_score),
    )


OLMES_TASK_METRICS: dict[str, str] = {
    "arc_challenge": "acc_mutual_info",
    "commonsense_qa": "acc_mutual_info",
    "openbookqa": "acc_mutual_info",
    "arc_easy": "acc_norm",
    "hellaswag": "acc_norm",
    "piqa": "acc_norm",
    "sciq": "acc_norm",
    "mmlu": "acc_norm",
    "boolq": "acc",
    "winogrande": "acc",
}


def get_olmes_recommended_metric(task_name: str, *, default: str = "acc_bytes") -> str:
    """Return the OLMES recommended normalization metric for a benchmark family."""
    normalized = task_name.strip().casefold().replace("-", "_")
    if normalized in OLMES_TASK_METRICS:
        return OLMES_TASK_METRICS[normalized]
    for prefix, metric_name in OLMES_TASK_METRICS.items():
        if normalized.startswith(f"{prefix}_"):
            return metric_name
    return default


def register_builtin_filters() -> None:
    """Register all built-in filter plugins with the global PluginRegistry."""
    registry = get_registry("eval_studio.filters")
    builtins: dict[str, Any] = {
        "multi_choice_regex": MultiChoiceRegexFilter,
        "regex": RegexFilter,
        "take_first": TakeFirstFilter,
        "take_first_k": TakeFirstKFilter,
        "majority_vote": MajorityVoteFilter,
        "think_strip": ThinkStripFilter,
        "unicode_dash_normalize": UnicodeDashNormalizeFilter,
        "clinical_unit_strip": ClinicalUnitStripFilter,
        "clinical_normalize": ClinicalNormalizeFilter,
    }
    for filter_name, filter_cls in builtins.items():
        registry.register(filter_name, filter_cls, builtin=True)


register_builtin_filters()
