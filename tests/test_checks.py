import pytest

from pubmed_appraiser.checks.grim import grim_consistent, run_grim
from pubmed_appraiser.checks.signals import detect_signals, extract_sample_size
from pubmed_appraiser.checks.statcheck import run_statcheck
from pubmed_appraiser.models import StudyDesign

# --- statcheck -------------------------------------------------------------


def test_consistent_t_test():
    (r,) = run_statcheck("The groups differed, t(28) = 2.20, p = .036.")
    assert r.test == "t" and r.consistent and not r.gross_error


def test_inconsistent_t_test_is_gross_when_significance_flips():
    (r,) = run_statcheck("t(28) = 1.20, p = .03")  # true p ≈ .24
    assert not r.consistent and r.gross_error


def test_f_test_with_less_than():
    (r,) = run_statcheck("F(2, 57) = 3.45, p < .05")  # true p ≈ .039
    assert r.consistent


def test_correlation_and_chi_square():
    res = run_statcheck("r(48) = .32, p = .023 and χ2(1, N = 100) = 4.50, p = .034")
    assert {r.test for r in res} == {"r", "chi2"}
    assert all(r.consistent for r in res)


def test_rounding_of_statistic_is_tolerated():
    # t = 1.96 could be 1.955..1.965; df large; p = .05 is within rounding.
    (r,) = run_statcheck("t(1000) = 1.96, p = .05")
    assert r.consistent


def test_unicode_minus_and_z():
    (r,) = run_statcheck("z = −2.58, p = .01")
    assert r.consistent


def test_no_false_matches_in_plain_text():
    assert run_statcheck("We enrolled 120 patients (p = 0.04 overall).") == []


# --- GRIM ------------------------------------------------------------------


def test_grim_function():
    assert grim_consistent(3.50, 10, 2)  # 35/10
    assert not grim_consistent(3.47, 10, 2)  # no k/10 rounds to 3.47
    assert grim_consistent(3.47, 150, 2)  # n >= 100: test not applicable


def test_grim_extraction():
    res = run_grim("Group A scored higher (M = 5.19, SD = 1.2, n = 28).")
    assert len(res) == 1 and res[0].n == 28
    assert not res[0].consistent  # 145/28 = 5.18, 146/28 = 5.21


# --- signals ---------------------------------------------------------------

RCT_TEXT = """
This double-blind, placebo-controlled trial randomly assigned 412 patients using a
computer-generated sequence with allocation concealed by sealed opaque envelopes.
Analysis was by intention-to-treat. The trial was registered at ClinicalTrials.gov (NCT01234567).
A sample size of 400 gave 90% power. Five patients were lost to follow-up.
"""


def test_rct_signals_detected():
    sig = {s.key: s for s in detect_signals(RCT_TEXT, StudyDesign.RCT)}
    for key in [
        "randomisation",
        "sequence_generation",
        "allocation_concealment",
        "blinding",
        "itt",
        "registration",
        "power_calculation",
        "attrition",
    ]:
        assert sig[key].present, key
    assert "systematic_search" not in sig  # not applicable to trials
    assert sig["blinding"].evidence and "double-blind" in sig["blinding"].evidence


def test_spin_is_negative():
    sig = {s.key: s for s in detect_signals("Results showed a trend toward significance.", StudyDesign.COHORT)}
    assert sig["spin_language"].present and sig["spin_language"].weight < 0


def test_sample_size():
    assert extract_sample_size("We enrolled 1,234 adults and 56 controls.") == 1234
    assert extract_sample_size("In 2019, a total of 87 participants were recruited.") == 87
    assert extract_sample_size("No numbers here.") is None


@pytest.mark.parametrize(
    ("abstract", "n"),
    [
        ("Of 12,450 patients screened, 312 patients were randomised to aspirin or placebo.", 312),
        ("3,000 women were assessed for eligibility and 850 women were enrolled.", 850),
        ("Of 2,000 patients approached, 1,500 consented, of whom 1,200 patients were randomized.", 1200),
        ("We enrolled 19,114 persons; 9525 were randomly assigned to aspirin and 9589 to placebo.", 19114),
        ("This cohort study followed 52,000 adults for 10 years.", 52000),
    ],
)
def test_sample_size_skips_screening_counts(abstract, n):
    assert extract_sample_size(abstract) == n


def test_vetoed_mentions_do_not_count():
    sig = {
        s.key: s
        for s in detect_signals("This open-label trial was not blinded. Patients were randomised.", StudyDesign.RCT)
    }
    assert not sig["blinding"].present
    sig = {s.key: s for s in detect_signals("Data availability: no new data were created.", StudyDesign.COHORT)}
    assert not sig["data_availability"].present


def test_mention_of_future_prospective_work_is_not_prospective_design():
    text = "Findings require replication in prospective cohorts."
    assert not {s.key: s for s in detect_signals(text, StudyDesign.COHORT)}["prospective"].present
    text = "Participants were prospectively enrolled between 2010 and 2015."
    assert {s.key: s for s in detect_signals(text, StudyDesign.COHORT)}["prospective"].present


def test_abstract_only_skips_back_matter_signals():
    keys = {s.key for s in detect_signals("Some abstract.", StudyDesign.COHORT, abstract_only=True)}
    assert not keys & {"coi", "funding", "data_availability", "limitations"}
