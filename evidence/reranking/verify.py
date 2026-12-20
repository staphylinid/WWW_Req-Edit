"""Reproduce validation selection and compare the corresponding test rows."""
import csv
from pathlib import Path

ROOT = Path(__file__).parent
METRICS = "R10 N10 R20 N20 RLC10 LCPR10".split()


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def priority(row):
    return float(row["R10"]), float(row["N10"]), float(row["weight"])


def main():
    grid = rows("grid.csv")
    for record in rows("selection.csv"):
        dataset, method = record["dataset"], record["method"]
        subset = [row for row in grid if row["dataset"] == dataset]
        runs = [row for row in subset if row["method"] == method]
        best = max((row for row in runs if row["split"] == "valid"), key=priority)
        test = next(row for row in runs if row["split"] == "test"
                    and row["weight"] == best["weight"])
        base = next(row for row in subset if row["method"] == "SASRec"
                    and row["split"] == "test")
        print(dataset, method, "selected", best["weight"], "recorded",
              record["selected_lambda"], "validation R10", best["R10"])
        print("  test", " ".join(f"{k}={float(test[k]):.4f}" for k in METRICS))
        print("  metrics differing from SASRec at four decimals",
              [k for k in METRICS if round(float(test[k]), 4) != round(float(base[k]), 4)])

    changes = rows("mmr_rank_changes.csv")
    for dataset, weight in sorted({(r["dataset"], r["weight"]) for r in changes}):
        subset = [r for r in changes if (r["dataset"], r["weight"]) == (dataset, weight)]
        print(dataset, "MMR", weight, "changed top-20 lists",
              sum(int(r["users"]) for r in subset if int(r["changed_positions20"])),
              "changed top-10 sets",
              sum(int(r["users"]) for r in subset if int(r["replaced_items10"])))


if __name__ == "__main__":
    main()
