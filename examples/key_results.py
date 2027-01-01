"""Read the values shown in the repository overview. Python standard library only."""
import csv
from math import fsum, isclose
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "Data"


def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    endpoints = [r for r in read("endpoints") if r["name"] == "Parker1" and r["d"] == "2"]
    for r in sorted(endpoints, key=lambda x: x["type"]):
        reduction = 1 - float(r["X"]) / float(r["A"])
        print(f'P1 Z, {r["type"]} score, {r["m"]} exchanges: {reduction:.2%} reduction')

    pairs = read("paired")
    for r in pairs:
        combined = float(r["direct2"]) + float(r["rest2"])
        if not isclose(combined, float(r["g2"]), abs_tol=1e-8):
            raise ValueError(f'Energy mismatch in {r["name"]}, direction {r["d"]}')
    retained = fsum(float(r["rest2"]) for r in pairs)
    total = fsum(float(r["g2"]) for r in pairs)
    ranked = sum(float(r["g2"]) > 0 for r in pairs)
    majority = sum(float(r["rest2"]) > float(r["direct2"]) for r in pairs)
    print(f"Higher score gives larger reduction: {ranked}/{len(pairs)} pairs")
    print(f"Retained share on the refined mesh: {retained / total:.2%}")
    print(f"Retained contribution exceeds exchanged contribution: {majority}/{len(pairs)} pairs")

    tasks = read("tasks")
    for group in "ABCD":
        cases = [r for r in tasks if r["group"] == group]
        passed = sum(r["key"] != "-" and abs(float(r["g"]) - 0.10) <= 0.035
                     and float(r["h"]) <= 0.05 for r in cases)
        trials = max(int(r["cost"]) for r in cases) // 3
        print(f"Group {group}: {passed}/{len(cases)} tasks, at most {trials} trials")

    series = {int(r["target"]): r for r in read("Parker_Z") if r["k"] == "4"}
    for t in (10, 20, 30):
        drop = 1 - float(series[t]["Ez"]) / float(series[0]["Ez"])
        print(f"P1 Z, target {t}%, {series[t]['m']} exchanges: {drop:.2%} reduction")


if __name__ == "__main__":
    main()
