"""Running cases in parallel and saving results."""

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
STATUS = ('single', 'joint')


def rng(stream, *key):
    return np.random.default_rng([stream, *key])


def parallel(f, jobs, workers, chunk=8):
    """Each job returns a list of rows; the rows are returned in the order of the jobs."""
    t = time.time()
    with ProcessPoolExecutor(workers) as ex:
        rows = [x for r in ex.map(f, jobs, chunksize=chunk) for x in r]
    print(f'{f.__module__}.{f.__name__}: {len(jobs)} cases in {time.time() - t:.0f} s', flush=True)
    return rows


def save(rows, name, columns):
    d = pd.DataFrame(rows, columns=columns.split() if isinstance(columns, str) else columns)
    assert d.columns.is_unique
    d.to_csv(os.path.join(RESULTS, name), index=False)
    return d
