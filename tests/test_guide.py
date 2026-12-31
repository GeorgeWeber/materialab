# Copyright 2026 Brodan Richter
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this
# file except in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

import importlib.util
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

GUIDE = Path(__file__).parents[1] / "docs" / "guide"
PAGES = sorted(page.name for page in GUIDE.glob("*.md"))


@pytest.fixture
def run_page():
    spec = importlib.util.spec_from_file_location("run_guide", GUIDE / "run_guide.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    backend = plt.get_backend()
    plt.switch_backend("Agg")
    yield module.run_page
    plt.switch_backend(backend)


# The warnings are part of what the pages explain.
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("page", PAGES)
def test_page_prints_what_it_says(run_page, page, monkeypatch):
    monkeypatch.chdir(GUIDE.parents[1])  # the pages name files from there
    printed, expected = run_page(page)

    assert printed == expected


@pytest.mark.parametrize("page", PAGES)
def test_links_between_files_lead_somewhere(page):
    text = (GUIDE / page).read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)#\s]+)[^)]*\)", text)
    missing = [
        link
        for link in links
        if not link.startswith("http") and not (GUIDE / link).exists()
    ]

    assert links
    assert missing == []
