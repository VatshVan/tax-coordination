"""Run experiments. Usage: python run.py NAME [WORKERS], with NAME from the list below, or `all`."""

import os
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
from experiments import (  # noqa: E402
    accuracy,
    examples,
    extensions,
    integer_program,
    large,
    main_design,
    replanning,
    robustness,
    scale,
    sensitivity,
    survey,
)

EXPERIMENTS = {  # approximate minutes on 11 cores
    'single': main_design.single,
    'joint': main_design.joint,
    'random': main_design.random,
    'paths': main_design.paths,  # 1.5, 1.5, 0.3, 1
    'sampling': extensions.sampling,
    'horizon': extensions.horizon,
    'features': extensions.features,  # 2, 1, 3
    'robustness': robustness.run,
    'accuracy': accuracy.run,
    'examples': examples.run,  # 4, 1.5, 0.3
    'large_development': large.development_set,
    'large_test': large.test_set,  # 15, 30
    'survey': survey.run,
    'replanning': replanning.run,
    'scale': scale.run,
    'integer': integer_program.run,
    'sensitivity': sensitivity.run,
}

if __name__ == '__main__':
    name, workers = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else os.cpu_count() - 1
    for f in (EXPERIMENTS.values() if name == 'all' else [EXPERIMENTS[name]]):
        f(workers)
