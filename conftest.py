"""Repo-root pytest setup.

The suite lives in ``src/env/gymnasium/tests`` and ``src/data/tests``. Scratch
probes in ``src/investigation`` are not part of it, but a file named
``*_test.py`` is collected like a test module wherever it sits, and collection
imports it - so a probe that connects to BeamNG as it is imported starts the
game before a single test runs. Marker deselection happens after collection, so
``-m "not game"`` cannot prevent that; the files have to be skipped outright.
"""

collect_ignore_glob = ["src/investigation/*_test.py"]
