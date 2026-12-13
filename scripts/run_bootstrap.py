from __future__ import annotations

import argparse
from pathlib import Path

from ecg_missing.bootstrap import bootstrap_predictions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Patient-cluster bootstrap confidence intervals"
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = bootstrap_predictions(
        predictions_path=args.predictions,
        metrics_path=args.metrics,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8")
    print(f"Saved bootstrap results: {output}")
    print(result.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
