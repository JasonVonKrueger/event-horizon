"""Runs every simulation test, one process per test, several at a time.

Works with any Python that has numpy (Blender's bundled one does).
Usage: python tests/run_tests.py [-j N]
"""
import os
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)


def ids(suite):
    for t in suite:
        if isinstance(t, unittest.TestSuite):
            yield from ids(t)
        else:
            yield t.id()


def one(test):
    t = time.time()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-m", "unittest", test], cwd=here, env=env, capture_output=True, text=True)
    return test, r.returncode == 0, time.time() - t, r.stderr


if __name__ == "__main__":
    jobs = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else max(1, min(8, (os.cpu_count() or 2) // 2))
    tests = list(ids(unittest.defaultTestLoader.discover(here, "test_simulation.py")))
    tests.sort(key=lambda n: "Voyage" not in n)         # long flights first, so none is left running alone at the end
    t0 = time.time()
    with ThreadPoolExecutor(jobs) as ex:
        results = list(ex.map(one, tests))
    for name, ok, dt, err in results:
        print(f"{'PASS' if ok else 'FAIL'} {dt:6.1f}s {name}")
        if not ok:
            print(err)
    bad = sum(not r[1] for r in results)
    print(f"{len(results) - bad}/{len(results)} passed in {time.time() - t0:.1f}s")
    sys.exit(bool(bad))
