"""Run from the project root AFTER `python run_phase3.py --final`.
Reads the Test CSVs and writes three LaTeX blocks next to the report."""
from pathlib import Path

import pandas as pd

R = Path(r"D:\semester 8\Data\NYC_TLC\reports\phase3")
BASE = "Baseline_ZoneWeekendHourMedian"
MODELS = ["Ridge", "RandomForest", "HistGradientBoosting"]
NAMES = {"Ridge": "Ridge", "RandomForest": "Random Forest",
         "HistGradientBoosting": "HistGB", BASE: "Median baseline"}
CLUSTERS = ["Peripheral dropoff sinks", "Quiet outer periphery", "Dense residential",
            "Office / commuter hubs", "Transit / nightlife", "Airports"]


def esc(text):
    for a, b in (("&", r"\&"), ("_", r"\_"), ("%", r"\%"), ("#", r"\#")):
        text = str(text).replace(a, b)
    return text


def table(header, rows, caption, cols):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    return ("\\begin{table}[H]\n\\centering\n\\small\n\\begin{tabular}{" + cols + "}\n\\toprule\n"
            + " & ".join(header) + " \\\\\n\\midrule\n" + body
            + "\n\\bottomrule\n\\end{tabular}\n\\caption{" + caption + "}\n\\end{table}\n")


def save(name, text):
    (R / name).write_text(text, encoding="utf-8")
    print(f"\n===== {R / name} =====\n{text}")


# ---------------- 1. uncertainty
boot = pd.read_csv(R / "test_bootstrap_uncertainty.csv").set_index("Model")
rows, verdicts = [], []
for m in MODELS + [BASE]:
    r = boot.loc[m]
    lo, hi = r[f"delta_vs_{BASE}_CI_low"], r[f"delta_vs_{BASE}_CI_high"]
    delta = "--" if m == BASE else f"[{lo:+.3f}, {hi:+.3f}]"
    rows.append([NAMES[m], f"[{r.MAE_CI_low:.3f}, {r.MAE_CI_high:.3f}]", delta])
    if m != BASE:
        verdict = ("reliably worse than" if lo > 0 else "reliably better than" if hi < 0
                   else "not reliably different from")
        verdicts.append(f"{NAMES[m]} is {verdict} the median baseline")
save("block_uncertainty.tex",
     table(["Model", r"95\% CI of MAE", r"95\% CI of MAE minus baseline"], rows,
           "Bootstrap intervals on Test. A positive difference means worse than the baseline.", "lrr")
     + "On Test MAE, " + "; ".join(verdicts) + ".\n")

# ---------------- 2. subgroups
sg = pd.read_csv(R / "test_subgroup_errors.csv", dtype={"group": str})
out = ""
for gtype, title in (("borough", "Borough"), ("phase2_cluster", "Zone cluster")):
    part = sg[sg.group_type == gtype]
    if part.empty:
        continue
    mae = part.pivot(index="group", columns="Model", values="MAE")
    info = part.drop_duplicates("group").set_index("group")
    rows = []
    for g in mae.index:
        label = CLUSTERS[int(float(g))] if gtype == "phase2_cluster" else esc(g)
        vals = [mae.loc[g, m] for m in MODELS] + [info.loc[g, "baseline_MAE"]]
        best = min(vals)
        rows.append([label, f"{int(info.loc[g, 'n']):,}".replace(",", "{,}")]
                    + [f"\\textbf{{{v:.3f}}}" if v == best else f"{v:.3f}" for v in vals])
    out += table([title, "Rows", "Ridge", "RF", "HistGB", "Baseline"], rows,
                 f"Test MAE by {title.lower()} (lowest in bold).", "lrrrrr")
zones = sg[sg.group_type == "zone"]
wins = []
for m in MODELS:
    z = zones[zones.Model == m]
    wins.append(f"{NAMES[m]} in {(z.MAE < z.baseline_MAE).sum()}")
out += (f"Out of {zones.group.nunique()} zones, the model has a lower MAE than the median "
        "baseline as follows: " + ", ".join(wins) + ". Busy areas have larger absolute errors "
        "because their net flow is larger, so MAE should be compared between models within a "
        "group more than between groups.\n")
save("block_subgroups.tex", out)

# ---------------- 3. largest errors (selected model = Random Forest)
e = pd.read_csv(R / "test_largest_error_cases.csv", parse_dates=["hour_ts"])
n = len(e)
wrong_sign = (e.prediction * e.net_flow) < 0
under = ~wrong_sign & (e.prediction.abs() < e.net_flow.abs())
over = ~wrong_sign & ~under
kinds = [["Change underestimated (right direction, too small)", str(under.sum())],
         ["Change overestimated (right direction, too large)", str(over.sum())],
         ["Wrong direction (surplus and shortage confused)", str(wrong_sign.sum())]]
top_zones = ", ".join(f"{esc(z)} ({c})" for z, c in e.Zone.value_counts().head(5).items())
top_hours = ", ".join(f"{h:02d}:00 ({c})" for h, c in e.hour_ts.dt.hour.value_counts().head(5).items())
cases = [[r.hour_ts.strftime("%b %d, %H:%M"), esc(r.Zone), f"{r.net_flow:.0f}", f"{r.prediction:.0f}"]
         for r in e.head(5).itertuples()]
pred = pd.read_csv(R / "test_predictions.csv", parse_dates=["hour_ts"])
last = pred.hour_ts == pred.hour_ts.max()
save("block_errors.tex",
     f"The {n} largest absolute errors of Random Forest on Test were grouped by type.\n"
     + table(["Error type", "Cases"], kinds, f"Types among the {n} largest errors.", "lr")
     + f"Most frequent zones (number of cases): {top_zones}.\n"
     + f"Most frequent hours: {top_hours}.\n"
     + table(["Time", "Zone", "Actual", "Predicted"], cases, "Five largest errors.", "llrr")
     + f"As a check made after the Test evaluation, removing the biased final hour changes the "
       f"Random Forest Test MAE from {pred.signed_error.abs().mean():.3f} to "
       f"{pred[~last].signed_error.abs().mean():.3f}.\n")