# Contributing

Thank you for improving ChronoWeave.

1. Create a focused branch and keep one concern per pull request.
2. Add or update tests for every behavioral change.
3. Run `python -m unittest discover -s tests -v`.
4. Run `python benchmarks/run_benchmarks.py` when changing retrieval, scoring, or backend behavior.
5. Document any change to persistence, evidence semantics, or benchmark methodology.

Do not commit virtual environments, local WAL files, snapshots, API keys, or benchmark artifacts from a different machine without labeling them.
