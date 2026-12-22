"""Parse the Bayes-PFL logs -> results/metrics.json and tables/summary.csv.

results/logs/<dataset>/seed<k>/log.txt is written by the authors' test.py. Its table has one row per category and a 'mean' row (x100, rounded
to 2 decimals by the authors' code). PRO comes from the 'PRO <category>: x' / 'PRO mean: x' lines added by run_bayespfl.py, because the
released metric code prints aupro_px = 0. The reproduced value is the mean over seeds; std is the sample standard deviation over seeds.
"""
import csv, glob, json, os, re, statistics as st

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MAP = {"I-AUROC": "auroc_sp", "I-F1max": "f1_sp", "I-AP": "ap_sp", "P-AUROC": "auroc_px", "PRO": "pro", "P-AP": "ap_px"}


def parse(path):
    head, rows, pro = None, {}, {}
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.search(r"PRO (\w+): ([\d.]+)", line)
        if m:
            pro[m.group(1)] = float(m.group(2))
        elif "| objects" in line:
            head = [c.strip() for c in line.split("|")[1:-1]]
        elif head and line.startswith("|") and not set(line.strip()) <= set("|:-"):
            row = dict(zip(head, [c.strip() for c in line.split("|")[1:-1]]))
            name = row.pop("objects")
            rows[name] = {k: float(v) for k, v in row.items() if k not in ("aupro_px", "aupro_sp")}
    for k, v in pro.items():
        rows[k]["pro"] = v
    return rows if "mean" in pro and "mean" in rows else None


def main():
    runs = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "logs", "*", "seed*", "log.txt"))):
        rows = parse(p)
        if rows:
            runs.setdefault(p.split(os.sep)[-3], {})[re.search(r"seed(\d+)", p).group(1)] = rows
    json.dump(runs, open(os.path.join(ROOT, "results", "metrics.json"), "w"), indent=1)
    out = []
    for ds, pv in json.load(open(os.path.join(ROOT, "paper_values.json")))["zeroshot_table1"].items():
        for m, p in pv.items():
            v = [r["mean"][MAP[m]] for r in runs.get(ds, {}).values()]
            if v:
                out.append(dict(setting="0-shot", dataset=ds, metric=m, n_runs=len(v), mine=f"{st.mean(v):.2f}", std=f"{st.stdev(v):.2f}" if len(v) > 1 else "",
                                paper=p, paper_std="", diff=f"{st.mean(v) - p:+.2f}"))
    os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
    with open(os.path.join(ROOT, "tables", "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["setting", "dataset", "metric", "n_runs", "mine", "std", "paper", "paper_std", "diff"], lineterminator="\n")
        w.writeheader(); w.writerows(out)
    for r in out:
        print(f"| {r['dataset']} | {r['metric']} | {r['paper']} | {r['mine']} ± {r['std']} | {r['diff']} | n={r['n_runs']}")


if __name__ == "__main__":
    main()
