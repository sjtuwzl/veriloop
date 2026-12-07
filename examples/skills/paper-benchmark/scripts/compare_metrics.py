"""计算基线与改进方案指标差异的示例技能脚本。"""

from __future__ import annotations

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=float, required=True)
    parser.add_argument("--improved", type=float, required=True)
    parser.add_argument("--metric", type=str, default="score")
    ns = parser.parse_args()

    diff = ns.improved - ns.baseline
    rel_pct = (diff / ns.baseline * 100.0) if abs(ns.baseline) > 1e-12 else 0.0
    print(
        json.dumps(
            {
                "metric": ns.metric,
                "baseline": ns.baseline,
                "improved": ns.improved,
                "abs_diff": round(diff, 4),
                "rel_change_pct": round(rel_pct, 2),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
