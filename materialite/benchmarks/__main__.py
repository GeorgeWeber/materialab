"""Score a file of answers: python -m materialite.benchmarks pore answers.txt"""

import sys

from materialite.benchmarks import Pore, SixtyFour

name, path = sys.argv[1:]
benchmarks = {"pore": Pore, "sixty-four": SixtyFour}
print(f"{benchmarks[name]().score(path):.3f}")
