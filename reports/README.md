# materialab reports

Experimental features for [Materialite](https://github.com/nasa/materialite), NASA's open-source package for microstructure modeling, from an [independent fork](https://github.com/GeorgeWeber/materialab). They are not part of Materialite and not endorsed by NASA.

| Report | The idea |
|---|---|
| [Provenance](provenance/README.md) | Metal that remembers: each stress simulation starts from what came before |
| [Caliper](caliper/README.md) | Load steps for the error you accept: name the stress error, not the number of steps |
| [Coupon](coupon/README.md) | Cut it anywhere: calculate only the piece you want of a part too big to calculate |

Every number and figure is rebuilt by `python reports/build.py <name>`, in an environment with Materialite's dependencies, `pytest` and `pytest-mock`. It exports the commits named in the report's `report.json` to a temporary folder, so your checkout is not touched.
