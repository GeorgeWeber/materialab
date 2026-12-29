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
Commands for the sheets of ``materialite.properties``::

    python -m materialite.heat_sheet stamp my_alloy.json    # renew the fingerprints
    python -m materialite.heat_sheet check IN718            # do the links still hold?
"""

import sys

from materialite.properties import check_sources, stamp_sheet


def main(arguments):
    if len(arguments) == 2 and arguments[0] == "stamp":
        changed = stamp_sheet(arguments[1])
        return "Fingerprints renewed: " + (", ".join(changed) or "none")
    if len(arguments) == 2 and arguments[0] == "check":
        lines = [
            "  ".join(filter(None, [status.ljust(15), source, link, detail]))
            for source, link, status, detail in check_sources(arguments[1])
        ]
        return "\n".join(lines)
    return __doc__.strip()


if __name__ == "__main__":
    print(main(sys.argv[1:]))
