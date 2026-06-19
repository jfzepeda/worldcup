"""CLI: `python -m worldcup_ml.ingest.cli`."""

from __future__ import annotations

import argparse

from .results import ingest_results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Ingesta de datos crudos.")
    p.add_argument("--force", action="store_true", help="ignora caché y re-descarga")
    args = p.parse_args(argv)
    report = ingest_results(force=args.force)
    print(f"results: rows={report.rows} cache={report.from_cache} -> {report.out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
