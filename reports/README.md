# materialab reports

Experimental features for [Materialite](https://github.com/nasa/materialite), NASA's open-source package for microstructure modeling. They live in this [independent fork](https://github.com/GeorgeWeber/materialab), are not part of Materialite, and are not endorsed by NASA.

Each report states what a feature does, what was measured, and what was not. Every number and figure in it is rebuilt by one command.

| Report | What it is for | Status |
|---|---|---|
| [Provenance](provenance/README.md) | Stress simulations that continue from the last one | Working prototype |

## Rebuilding a report

In an environment with Materialite's dependencies, `pytest` and `pytest-mock`, with the branches named in the report's `report.json` fetched:

```bash
python reports/build.py provenance             # run every experiment again
python reports/build.py provenance curve       # run one experiment, then redraw
python reports/build.py provenance --draw      # redraw from results.json
```

The code of each branch is exported to a temporary folder, so your checkout is not touched. To start a new report, copy [`TEMPLATE.md`](TEMPLATE.md).
