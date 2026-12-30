import importlib.util
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from numpy.testing import assert_allclose

GUIDE = Path(__file__).parents[1] / "docs" / "guide"
NUMBER = r"\d+(?:\.\d+)?(?:e[+-]\d+)?"


@pytest.fixture
def run_page():
    spec = importlib.util.spec_from_file_location("run_guide", GUIDE / "run_guide.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    backend = plt.get_backend()
    plt.switch_backend("Agg")
    yield module.run_page
    plt.switch_backend(backend)


# The warnings are part of what the page explains.
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("page", ["getting_started.md", "core_sample.md"])
def test_page_prints_what_it_says(run_page, page):
    printed, expected = run_page(page)

    assert re.sub(NUMBER, "#", printed) == re.sub(NUMBER, "#", expected)
    # Grain counts can move a little with the version of NumPy or the machine.
    assert_allclose(
        [float(n) for n in re.findall(NUMBER, printed)],
        [float(n) for n in re.findall(NUMBER, expected)],
        rtol=0.05,
        atol=0.011,
    )


@pytest.mark.parametrize("page", sorted(GUIDE.glob("*.md")), ids=lambda p: p.name)
def test_links_between_files_lead_somewhere(page):
    links = re.findall(r"\]\(([^)#\s]+)[^)]*\)", page.read_text(encoding="utf-8"))
    missing = [
        link
        for link in links
        if not link.startswith("http") and not (page.parent / link).exists()
    ]

    assert links
    assert missing == []
