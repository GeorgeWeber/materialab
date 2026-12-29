"""Score a file of answers: python -m materialite.benchmarks pore answers.txt"""

import sys

from materialite.benchmarks import benchmark

name, path = sys.argv[1:]
print(f"{benchmark(name).score(path):.3f}")
