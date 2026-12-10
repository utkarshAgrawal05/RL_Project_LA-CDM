"""Failure analysis of the LA-CDM test runs: GRPO (results/test/lacdm_grpo), GiGPO (gigpo), VinePPO (vineppo),
5 evaluation seeds x 240 test patients each (DA-verdict trajectories).

Writes results/analysis/lacdm_failures/{report.txt, report.json}. Sections:
  A  per-class recall, confusion (label -> diagnosis, None = invalid/undiagnosed)
  B  hypothesis-agent counterfactuals: answer = HA's last / first hypothesis; DA answer with HA fallback when invalid
  C  error types among valid wrong answers: DA overrode a correct HA / followed a wrong HA / both wrong, different
  D  tests: accuracy by number of tests and by imaging; available-but-not-ordered imaging among errors
  E  per-patient consistency over the 5 seeds; majority vote over the 5 rollouts (and its test cost = union of tests)
  F  accuracy by the HA's final confidence
  G  pancreatitis: lipase / amylase orderable? present in the raw labs? elevated?

    python src/analyze_lacdm_failures.py
"""
import ast
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.b200_common import CLASSES, EXP, load_cfg, load_split  # noqa: E402

SYSTEMS = {"grpo": "lacdm_grpo", "gigpo": "gigpo", "vineppo": "vineppo"}  # results/test/<dir> written by the run_eval.sh scripts
OUT = EXP / "results" / "analysis" / "lacdm_failures"
IMAGING = {"ct", "ultrasound", "mri", "radiograph"}
LIPASE, AMYLASE = 50956, 50867


def mca(pred, lab):
    pred, lab = np.array(pred, dtype=object), np.array(lab, dtype=object)
    return float(np.mean([(pred[lab == c] == c).mean() for c in CLASSES]))


def num(s):
    m = re.search(r"-?\d+(\.\d+)?", str(s))
    return float(m.group()) if m else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg()
    ds = load_split(cfg, "test")
    costs = {k.lower(): v for k, v in dict(cfg.evaluation.test_costs_usd).items()}
    items = {int(ds[i]["patient_id"]): ds[i] for i in range(len(ds))}
    avail = {pid: {t.lower(): v != "not available.\n" for t, v in it["test_results"].items()} for pid, it in items.items()}
    lines, rep = [], {}

    def p(s=""):
        lines.append(s); print(s, flush=True)

    for name, d in SYSTEMS.items():
        rows = []
        for s in range(5):
            for l in open(EXP / "results" / "test" / d / f"trajectories_seed{s}.jsonl"):
                r = json.loads(l); r["seed"] = s; rows.append(r)
        df = pd.DataFrame(rows)
        df["dx"] = df["diagnosis"].where(df["diagnosis"].notna(), None)
        df["correct"] = df["dx"] == df["label"]
        df["ha_last"] = df["hypotheses"].map(lambda h: h[-1] if h else None)
        df["ha_first"] = df["hypotheses"].map(lambda h: h[0] if h else None)
        df["conf_last"] = df["confidences"].map(lambda c: c[-1] if c and c[-1] is not None else np.nan)
        df["n_tests"] = df["provided_tests"].map(len)
        df["cost"] = df["provided_tests"].map(lambda t: sum(costs.get(x, 0) for x in t))
        df["imaging"] = df["provided_tests"].map(lambda t: bool(IMAGING & set(t)))
        R = {}
        p(f"==================== {name} ({d}) ====================")
        # A
        R["mca"], R["acc"], R["invalid"] = mca(df.dx, df.label), float(df.correct.mean()), float(df["invalid"].mean())
        R["recall"] = {c: float(df[df.label == c].correct.mean()) for c in CLASSES}
        conf = pd.crosstab(df.label, df.dx.fillna("NONE"))
        p(f"[A] mca {R['mca']:.3f} acc {R['acc']:.3f} invalid {R['invalid']:.3f} | recall " + " ".join(f"{c[:5]} {v:.3f}" for c, v in R["recall"].items()))
        p("    confusion (rows = label, all 5 seeds):\n" + conf.to_string())
        R["confusion"] = conf.to_dict()
        # B
        fb = df.dx.where(df.dx.notna(), df.ha_last)
        R["cf"] = {"ha_last": mca(df.ha_last, df.label), "ha_first": mca(df.ha_first, df.label), "da_with_ha_fallback": mca(fb, df.label),
                   "ha_last_acc": float((df.ha_last == df.label).mean()), "ha_first_acc": float((df.ha_first == df.label).mean())}
        p(f"[B] mca if answer = HA last hyp {R['cf']['ha_last']:.3f} | HA first hyp (history only) {R['cf']['ha_first']:.3f} | "
          f"DA + HA fallback when invalid {R['cf']['da_with_ha_fallback']:.3f}")
        ps = [(mca(g.dx, g.label), mca(g.ha_last, g.label)) for _, g in df.groupby("seed")]
        dif = np.array([h - d for d, h in ps])
        R["cf"]["per_seed_da_vs_ha_last"] = ps
        p("    per seed (DA, HA last): " + " ".join(f"({d:.3f},{h:.3f})" for d, h in ps) +
          f" | HA - DA = {dif.mean():+.3f} +- {dif.std(ddof=1):.3f}, HA better in {(dif > 0).sum()}/5 seeds")
        dis = df[df.dx != df.ha_last]
        R["cf"]["disagree"] = {"n": len(dis), "da_right": int(dis.correct.sum()), "ha_right": int((dis.ha_last == dis.label).sum())}
        p(f"    DA answer != HA last hyp in {len(dis)}/{len(df)} episodes: DA right {R['cf']['disagree']['da_right']}, "
          f"HA right {R['cf']['disagree']['ha_right']} (invalid DA counted as disagreement)")
        # C
        w = df[df.dx.notna() & ~df.correct]
        cats = Counter(("DA overrode correct HA" if h == l else "followed wrong HA" if h == x else "both wrong, different")
                       for h, l, x in zip(w.ha_last, w.label, w.dx))
        R["error_types"] = dict(cats); R["n_wrong_valid"] = len(w); R["n_invalid"] = int(df["invalid"].sum())
        p(f"[C] valid wrong {len(w)} / invalid {R['n_invalid']} (of {len(df)}): " + ", ".join(f"{k} {v}" for k, v in cats.items()))
        p("    wrong pairs (label -> dx): " + ", ".join(f"{a}->{b} {n}" for (a, b), n in Counter(zip(w.label, w.dx)).most_common(8)))
        # D
        byn = df.groupby(df.n_tests.clip(upper=3)).agg(n=("correct", "size"), acc=("correct", "mean"), cost=("cost", "mean"))
        p("[D] by #tests (3 = 3+):\n" + byn.to_string())
        R["by_n_tests"] = byn.reset_index().to_dict(orient="list")
        img = df.groupby("imaging").agg(n=("correct", "size"), acc=("correct", "mean"))
        p("    by imaging ordered:\n" + img.to_string())
        errs = df[~df.correct]
        miss = Counter()
        for _, r in errs.iterrows():
            for t in ("ct", "ultrasound", "mri"):
                if avail[int(r.patient_id)].get(t) and t not in r.provided_tests:
                    miss[t] += 1
        R["errors_with_available_unordered"] = dict(miss)
        p(f"    errors ({len(errs)}) where an AVAILABLE test was not ordered: " + ", ".join(f"{t} {n}" for t, n in miss.items()))
        p("    tests ordered per class: " + " | ".join(f"{c[:5]}: " + ", ".join(f"{t} {n / max(1, (df.label == c).sum()):.2f}" for t, n in
               Counter(t for ts in df[df.label == c].provided_tests for t in ts).most_common(4)) for c in CLASSES))
        # E
        g = df.groupby("patient_id")
        ncor = g.correct.sum()
        dist = ncor.value_counts().sort_index()
        R["patients_by_n_correct"] = {int(k): int(v) for k, v in dist.items()}
        p("[E] patients by #seeds correct (0..5): " + ", ".join(f"{k}:{v}" for k, v in dist.items()))
        votes, ucost, labs = [], [], []
        for pid, gg in g:
            c = Counter(x for x in gg.dx if x is not None)
            if not c:
                c = Counter(gg.ha_last.dropna())
            top = max(c.values()) if c else 0
            cand = [k for k, v in c.items() if v == top]
            if len(cand) > 1:  # tie: highest summed HA final confidence for that answer
                cand = sorted(cand, key=lambda k: -gg[gg.dx == k].conf_last.fillna(0).sum())
            votes.append(cand[0] if cand else None); labs.append(gg.label.iloc[0])
            ucost.append(sum(costs.get(t, 0) for t in set(t for ts in gg.provided_tests for t in ts)))
        R["majority_vote"] = {"mca": mca(votes, labs), "acc": float(np.mean([a == b for a, b in zip(votes, labs)])),
                              "cost_union": float(np.mean(ucost)), "single_cost": float(df.cost.mean())}
        p(f"    majority vote over 5 rollouts: mca {R['majority_vote']['mca']:.3f} acc {R['majority_vote']['acc']:.3f} "
          f"(cost of the union of tests ${R['majority_vote']['cost_union']:.0f} vs ${R['majority_vote']['single_cost']:.0f} single)")
        always = ncor[ncor == 0].index
        p(f"    never-correct patients {len(always)}: labels " + str(dict(Counter(items[int(i)]["condition"] for i in always))))
        R["never_correct_ids"] = [int(i) for i in always]
        # F
        bins = pd.cut(df.conf_last, [-0.01, 0.5, 0.7, 0.8, 0.9, 1.0])
        fc = df.groupby(bins, observed=True).agg(n=("correct", "size"), acc=("correct", "mean"), tests=("n_tests", "mean"))
        p("[F] DA accuracy by HA final confidence:\n" + fc.to_string())
        rep[name] = R
        p()

    # G: pancreatitis + lipase
    raw = pd.read_csv(EXP / "data" / "test.csv")
    orderable = {t: bool({LIPASE, AMYLASE} & set(ids)) for t, ids in ds.test_ids.items()}
    G = {"lipase_or_amylase_in_panel": orderable}
    p("[G] lipase/amylase inside an orderable panel: " + str(orderable))
    has, high, n_by = Counter(), Counter(), Counter()
    for _, r in raw.iterrows():
        lab = r["Label"]; n_by[lab] += 1
        labs = ast.literal_eval(r["Laboratory Tests"])
        try:
            upper = ast.literal_eval(str(r["Reference Range Upper"]).replace("nan", "None"))
        except (ValueError, SyntaxError):
            upper = {}
        if LIPASE in labs:
            has[lab] += 1
            v, u = num(labs[LIPASE]), num(upper.get(LIPASE)) if isinstance(upper, dict) else None
            if v is not None and (u or 60) and v >= 3 * (u or 60):
                high[lab] += 1
    G["lipase_present"] = {k: f"{has[k]}/{n_by[k]}" for k in n_by}
    G["lipase_ge_3x_uln"] = {k: f"{high[k]}/{n_by[k]}" for k in n_by}
    p("    lipase in raw labs (test split): " + str(G["lipase_present"]))
    p("    lipase >= 3x ULN: " + str(G["lipase_ge_3x_uln"]))
    rep["G"] = G
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    json.dump(rep, open(OUT / "report.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
