"""Print the reproduced metrics next to the numbers reported in the paper."""
import json
import os
import sys

REPORT_DIR = "reports"
COLUMNS = ["Recall", "Precision", "F1", "Top-1", "Turns"]
PAPER = {
    "Note2Chat-ST": [46.2, 54.5, 46.1, 70.0, 17.3],
    "Note2Chat-MT": [55.4, 41.8, 43.8, 62.0, 27.5],
}


def read_report(name):
    path = os.path.join(REPORT_DIR, f"{name}_summary.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        report = json.load(f)
    return [
        report["average_recall"][0] * 100,
        report["average_precision"][0] * 100,
        report["average_f1"][0] * 100,
        report["diagnosis_rank"]["top_k_hits"]["top_1"]["rate"] * 100,
        report["average_turns"][0],
    ]


if __name__ == "__main__":
    print(f"{'':<26}" + "".join(f"{column:>11}" for column in COLUMNS))
    missing = []
    for name, paper in PAPER.items():
        print(f"{name + ' (paper)':<26}" + "".join(f"{value:>11.1f}" for value in paper))
        reproduced = read_report(name)
        if reproduced is None:
            missing.append(name)
            continue
        print(f"{name + ' (reproduced)':<26}" + "".join(f"{value:>11.1f}" for value in reproduced))
    if missing:
        sys.exit(f"No report found in {REPORT_DIR}/ for: {', '.join(missing)}")
