"""Unit tests for clinical normalization filters and lazy registry discovery."""

from __future__ import annotations

from eval_studio.core.registry import get_registry
from eval_studio.core.schema import FilterConfig, FilterEnsembleSpec
from eval_studio.scoring.filters import (
    ClinicalNormalizeFilter,
    ClinicalUnitStripFilter,
    FilterEnsemble,
    UnicodeDashNormalizeFilter,
    build_filter,
)


def test_clinical_normalize_vitamin_c_and_punctuation() -> None:
    flt = ClinicalNormalizeFilter()
    assert flt.apply(["Vitamin C."]) == ["vitamin c"]
    assert flt.apply(["Vitamin C"]) == ["vitamin c"]
    # Etiology words like "deficiency" are NOT stripped by default
    assert flt.apply(["  Vitamin C deficiency;  "]) == ["vitamin c deficiency"]
    # Explicit opt-in boilerplate_suffixes works when requested
    opt_flt = ClinicalNormalizeFilter(boilerplate_suffixes=("deficiency",))
    assert opt_flt.apply(["  Vitamin C deficiency;  "]) == ["vitamin c"]


def test_unicode_dash_and_numeric_range_normalization() -> None:
    dash_flt = UnicodeDashNormalizeFilter()
    assert dash_flt.apply(["60\u2013100 bpm"]) == ["60-100 bpm"]
    assert dash_flt.apply(["60 \u2013 100"]) == ["60-100"]
    assert dash_flt.apply(["60 \u2014 100"]) == ["60-100"]
    assert dash_flt.apply(["60 \u2212 100"]) == ["60-100"]

    norm_flt = ClinicalNormalizeFilter()
    # Preserves canonical unit tag instead of blind unit stripping
    assert norm_flt.apply(["60\u2013100 bpm"]) == ["60-100 bpm"]
    assert norm_flt.apply(["60 \u2013 100"]) == ["60-100"]


def test_clinical_unit_strip_blood_pressure_and_units() -> None:
    norm_flt = ClinicalNormalizeFilter()
    assert norm_flt.apply(["120/80 mmHg"]) == ["120/80 mmhg"]
    assert norm_flt.apply(["120/80 mm Hg."]) == ["120/80 mmhg"]
    assert norm_flt.apply(["1 g"]) == ["1000000 mcg"]
    assert norm_flt.apply(["1000 mg"]) == ["1000000 mcg"]
    assert norm_flt.apply(["0.5 mg"]) == ["500 mcg"]
    assert norm_flt.apply(["0.5 L"]) == ["500 ml"]
    assert norm_flt.apply(["99.6%"]) == ["99.6 %"]

    strip_flt = ClinicalUnitStripFilter()
    assert strip_flt.apply(["120/80 mmHg"]) == ["120/80"]


def test_clinical_unit_strip_and_normalize_non_numeric_safety() -> None:
    strip_flt = ClinicalUnitStripFilter()
    norm_flt = ClinicalNormalizeFilter()

    # Non-numeric trailing tokens matching unit names ('L', 'days') must NOT be corrupted
    assert strip_flt.apply(["Stage L"]) == ["Stage L"]
    assert strip_flt.apply(["for several days"]) == ["for several days"]

    assert norm_flt.apply(["Stage L"]) == ["stage l"]
    assert norm_flt.apply(["for several days"]) == ["for several days"]


def test_registry_lazy_discovery_and_filter_ensemble_build() -> None:
    reg = get_registry("eval_studio.filters")
    names = reg.list_names()
    for expected in (
        "clinical_normalize",
        "unicode_dash_normalize",
        "clinical_unit_strip",
    ):
        assert expected in names
        assert reg.is_builtin(expected)

    built = build_filter(FilterConfig(name="clinical_normalize"))
    assert isinstance(built, ClinicalNormalizeFilter)
    assert built.apply(["Vitamin C.", "60\u2013100 bpm", "120/80 mmHg"]) == [
        "vitamin c",
        "60-100 bpm",
        "120/80 mmhg",
    ]

    spec = FilterEnsembleSpec(
        name="clinical",
        steps=[
            FilterConfig(name="unicode_dash_normalize"),
            FilterConfig(name="clinical_unit_strip", params={"lowercase": True}),
        ],
    )
    ensemble = FilterEnsemble.from_spec(spec)
    assert ensemble.apply(["60 \u2013 100 bpm", "Stage L"]) == ["60-100", "stage l"]
