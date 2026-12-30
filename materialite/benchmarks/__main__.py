"""Score a file of answers: python -m materialite.benchmarks pore answers.txt"""

import sys

from materialite.benchmarks import Pore

name, path = sys.argv[1:]
print(f"{ {'pore': Pore}[name]().score(path):.3f}")
