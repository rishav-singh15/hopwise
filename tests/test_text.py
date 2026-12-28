"""The words of the app: no claim goes further than the study, and "simulated" is never missing."""
import re

import text
from hopwise.report import LIMITS, SIMULATED

from conftest import ROOT


def sentences(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from sentences(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from sentences(v)


def all_text():
    """Every string of text.py, and every page that people read in the repo."""
    for name, value in vars(text).items():
        if name.isupper() and name != "AVOID":
            for sentence in sentences(value):
                yield f"text.{name}", sentence
    for path in [ROOT / "README.md", *(ROOT / "docs").glob("*.md"), *(ROOT / "data").rglob("*.md")]:
        yield path.name, path.read_text("utf-8")
    for folder in ("src", "app"):
        for path in (ROOT / folder).rglob("*.py"):
            if path.name != "text.py":
                yield str(path.relative_to(ROOT)), path.read_text("utf-8")


def test_no_claim_goes_too_far():
    for place, sentence in all_text():
        for claim in text.AVOID:
            for hit in re.finditer(re.escape(claim) + r"(?!\?)", sentence.lower()):      # a question is not a claim
                before = sentence.lower()[max(0, hit.start() - 40):hit.start()]
                assert re.search(r"\b(not|no|nothing|never|nor)\b", before), f"{place}: {claim!r} in {sentence[:120]!r}"


def test_energy_is_called_modelled_or_simulated():
    assert "modelled energy" in text.HOME["saving_text"]
    assert "Simulated" in SIMULATED and "Not measured on a chip" in SIMULATED
    limits = " ".join(LIMITS)
    for limit in ("modelled", "one port", "Congestion", "axons and synapses", "not costed", "one main network size"):
        assert limit in limits


def test_every_page_with_energy_says_simulated():
    for page in ("home", "map", "design", "evidence", "method"):
        assert "text.SIMULATED" in (ROOT / "app" / "views" / f"{page}.py").read_text("utf-8"), page


def test_comparisons_name_what_they_compare_with():
    assert "Mt-KaHyPar, best of 5" in text.HOME["better_text"]
    assert "simple rule" in text.HOME["saving_text"]
    for method in ("EdgeMap style", "overlap paper style"):
        assert text.STUDY_METHOD[method].startswith("Our version")


def test_no_emoji_and_no_long_dashes():
    for place, sentence in all_text():
        found = re.findall("[\U0001F300-\U0001FAFF\u2600-\u26FF\u2014\u2013]", sentence)
        assert not found, f"{place}: {found}"


def test_layer_and_network_names():
    class Net:
        layers, inputs = (64, 8, 1), 64
    assert [text.layer_name(i, Net) for i in range(3)] == ["input", "hidden layer 1", "output"]
    assert text.network_name("L_post_s42") == "large, pruned after training"
    assert text.network_name("M_sparse") == "medium, pruned"
