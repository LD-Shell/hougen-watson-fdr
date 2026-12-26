# Hougen–Watson FDR

Code, simulation records and results for *False discovery control and experimental design for Hougen–Watson kinetics*, Olanrewaju M. Daramola.

The study tests each adsorption term of a Hougen–Watson rate equation with a conditional permutation test at a target false discovery rate of 0.10. It then compares ways of adding 12 runs to 12 correlated ones for detecting product inhibition and sizing a stirred-tank reactor.

## Contents

| Path | Contents |
| --- | --- |
| `Analysis.ipynb`, `Analysis.html` | Executed walk-through of the data, tests, figures and tables |
| `hwscreen/` | Rate equations, designs and selection methods |
| `experiments/`, `results/` | Calibration, power and case studies with their saved results |
| `study/evidence/` | Design comparison, reactor sizing, sensitivity checks and records |
| `data/` | Pentane data, provenance and the source register |

## Quick start

Python 3.12 on Linux.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python study/evidence/worked_example.py
.venv/bin/python study/evidence/run_study.py --render
```

The first script follows one simulated experiment. The second redraws the figures and table rows in `study/paper/` from the saved results. [REPRODUCE.md](REPRODUCE.md) covers the full simulations and maps each figure and table to its files.

## Data

The methanol and textbook tables are not redistributed. [REPRODUCE.md](REPRODUCE.md) explains how to restore them from [Slotboom (2020)](https://doi.org/10.17632/fxwg9nbz2z.1) and Fogler (2016). Sources and licences are in [data/DATASETS.md](data/DATASETS.md).

## Licence

Code is under the [MIT License](LICENSE). Third-party data, R packages and fonts keep their own terms.
