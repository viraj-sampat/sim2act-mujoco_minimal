# Usage: python eval/ablate.py --matrix "det=[ft,off];ground=[fusion,clip];text=[lora,frozen];track=[on,off]"
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
from typing import Dict, Iterable, List

from tabulate import tabulate

from sim2act.logging import create_logger


def parse_matrix(matrix: str) -> Dict[str, List[str]]:
    factors = {}
    for segment in matrix.split(';'):
        if not segment:
            continue
        key, values = segment.split('=')
        values = values.strip('[]')
        factors[key.strip()] = [v.strip() for v in values.split(',')]
    return factors


def combination_name(combo: Dict[str, str]) -> str:
    return '-'.join(f"{k}-{v}" for k, v in combo.items())


def load_metrics(path: Path) -> Dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate ablation metrics")
    parser.add_argument("--matrix", type=str, required=True)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-report", type=str, default="experiments/report.json")
    parser.add_argument("--out", type=str, default="experiments/ablate.csv")
    args = parser.parse_args()

    factors = parse_matrix(args.matrix)
    logger = create_logger("ablate")

    combinations: List[Dict[str, str]] = []
    keys = list(factors.keys())
    for values in itertools.product(*factors.values()):
        combinations.append(dict(zip(keys, values)))

    rows = []
    base_metrics = load_metrics(Path(args.base-report))
    for combo in combinations:
        name = combination_name(combo)
        report_path = Path(f"experiments/ablate/report_{name}.json")
        metrics = base_metrics if not report_path.exists() else load_metrics(report_path)
        rows.append({"name": name, "metrics": metrics})
        logger.info("Loaded metrics for %s from %s", name, report_path if report_path.exists() else args.base_report)

    table_data = []
    for row in rows:
        metrics = row["metrics"] or {}
        table_data.append([
            row["name"],
            metrics.get("map50"),
            metrics.get("grounding_top1"),
            metrics.get("control", {}).get("pid", {}).get("success"),
            metrics.get("control", {}).get("diff", {}).get("success"),
        ])
    print(tabulate(table_data, headers=["config", "map50", "ground_top1", "pid_success", "diff_success"], tablefmt="github"))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write("config,map50,ground_top1,pid_success,diff_success\n")
        for row in table_data:
            f.write(",".join(str(x) for x in row) + "\n")
    logger.info("Ablation summary written to %s", out_path)


if __name__ == "__main__":
    main()
