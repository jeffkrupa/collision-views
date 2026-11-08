`colviews` reads the ATLAS PHYSLITE, CMS NanoAOD and HepMC3 files of the shared-truth dataset and writes paired, ML-ready datasets.
Install with `pip install .`, or `pip install .[test]` to include the test dependencies.
Run the tests with `COLVIEWS_TESTDATA=<seed directory> PYTHONPATH=src python -m pytest -q`; without the data they fail, they never skip.
