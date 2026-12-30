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

"""
Run the Python code of the guide, and draw its pictures again::

    python docs/guide/run_guide.py

``tests/test_guide.py`` uses ``run_page`` to check that the pages still work.
"""

import contextlib
import io
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt

GUIDE = Path(__file__).parent


def run_page(page, save_pictures=False):
    """
    Run the Python blocks of a page in order, in one namespace.

    Returns what they printed and what the ``text`` blocks of the page say that they
    print. With ``save_pictures`` each ``plt.show()`` writes the next picture of the page.
    """
    text = (GUIDE / page).read_text(encoding="utf-8")
    code = re.findall(r"^```python\n(.*?)^```", text, re.M | re.S)
    expected = "".join(re.findall(r"^```text\n(.*?)^```", text, re.M | re.S))
    pictures = iter(re.findall(r"^!\[.*?\]\((.*?)\)", text, re.M))

    def show():
        if save_pictures:
            plt.savefig(GUIDE / next(pictures), dpi=110)
        plt.close("all")

    printed = io.StringIO()
    real_show, plt.show = plt.show, show
    try:
        with contextlib.redirect_stdout(printed):
            exec(compile("\n".join(code), page, "exec"), {"__name__": page})
    finally:
        plt.show = real_show
    return printed.getvalue(), expected


if __name__ == "__main__":
    plt.switch_backend("Agg")
    os.chdir(GUIDE.parents[1])  # the pages name files from there
    for page in sorted(GUIDE.glob("*.md")):
        print(run_page(page.name, save_pictures=True)[0])
