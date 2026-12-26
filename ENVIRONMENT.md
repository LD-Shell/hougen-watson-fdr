# Environment

All results were produced with CPython 3.12.3 on Linux x86_64 and the exact
package versions in `requirements.lock` (generated with `uv pip freeze`).
beamfeat is the PyPI release 0.9.0 (wheel SHA-256
`7259fbe20b2d1b506b570e0f26b94005a78e2ba554553ee32904d5a32f856a3e`, as published
on PyPI), archived on Zenodo at https://doi.org/10.5281/zenodo.25182578
(concept DOI https://doi.org/10.5281/zenodo.21619567).

## Setup

```bash
uv venv .venv --python 3.12.3
uv pip install --python .venv/bin/python -r requirements.lock
# or: python3.12 -m venv .venv && .venv/bin/pip install -r requirements.lock
```

## Threads

The studies run in process pools with one BLAS thread per process. Every
experiment script imports `experiments/common.py` first, which sets
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 before
numpy is loaded. Results do not depend on the number of workers: every cell
draws its random numbers from a seed derived from the cell's own parameters.
