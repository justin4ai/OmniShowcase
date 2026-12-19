import os
import sys
import json
import glob
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
CUR = os.path.dirname(HERE)
sys.path.insert(0, CUR)
from common.io_utils import vlm_client, call_cost, locate_multiview, REPO
from vlm.g2_scorecard import judge as g2_judge
from vlm.g3_recon import judge as g3_judge
from vlm.rubrics import G2_CRIT, G3_CRIT


def judge_retry(fn, *fa, tries=3):
    j, i, o = {}, 0, 0
    for _ in range(tries):
        j, i, o = fn(*fa)
        if isinstance(j, dict) and "is_qualified_score" in j:
            return j, i, o, True
    return j, i, o, False


def run_g2(d, client, g2_model):
    sid = os.path.basename(d)
    tg = f"{d}/target.mp4"
    views = locate_multiview(sid, os.path.dirname(d))
    if not views[0]:
        return None
    j2, i2, o2, ok2 = judge_retry(g2_judge, client, g2_model, tg, views)
    g2_ok = j2.get("is_qualified_score") == 1
    g2_fail = [c for c in G2_CRIT if j2.get(c + "_score") == 0]
    cost = call_cost(g2_model, i2, o2)
    row = {"sid": sid, "g2_parse_ok": ok2, "g2_qualified": g2_ok, "g2_fail": g2_fail, "g2": j2,
           "g3_parse_ok": None, "g3_qualified": None, "g3_fail": None, "g3": None}
    return row, g2_ok, ok2, cost


def run_g3(ds, row, client, g3_model):
    sid = row["sid"]
    cond = f"{ds}/{sid}/cond_mvsam3d.mp4"
    views = locate_multiview(sid, ds)
    if not os.path.exists(cond):
        row["verdict"] = "DROP"; row["g3_fail"] = ["no_cond"]
        return 0.0
    j3, i3, o3, ok3 = judge_retry(g3_judge, client, g3_model, cond, views)
    g3_ok = j3.get("is_qualified_score") == 1
    g3_fail = [c for c in G3_CRIT if j3.get(c + "_score") == 0]
    row.update(g3_parse_ok=ok3, g3_qualified=g3_ok, g3_fail=g3_fail, g3=j3)
    row["verdict"] = "PASS" if (ok3 and g3_ok) else ("ERROR" if not ok3 else "DROP")
    return call_cost(g3_model, i3, o3)


def write_report(ds, rows, g2_model, g3_model, cost):
    out = f"{ds}/_gate_report.json"
    npass = sum(r["verdict"] == "PASS" for r in rows)
    nerr = sum(r["verdict"] == "ERROR" for r in rows)
    ng2 = sum(r["verdict"] == "G2_PASS" for r in rows)
    ndrop = len(rows) - npass - nerr - ng2
    summary = {"ds": ds, "n": len(rows), "n_pass": npass, "n_drop": ndrop, "n_error": nerr,
               "n_g2pass_pending": ng2, "g2_model": g2_model, "g3_model": g3_model,
               "cost_total": round(cost, 5)}
    json.dump({"summary": summary, "rows": rows}, open(out, "w"), indent=1, ensure_ascii=False)
    return out, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, help="dataset folder with <sid_full>/target.mp4")
    ap.add_argument("--g2_model", default="gemini-2.5-flash")
    ap.add_argument("--g3_model", default="gemini-2.5-flash")
    ap.add_argument("--stage", choices=["g2", "g3"], required=True,
                    help="g2: judge target videos; g3: judge reconstructions of the G2 passes")
    ap.add_argument("--picks_out", default=None,
                    help="--stage g2: write G2 passes as {'sids': [...]}")
    a = ap.parse_args()

    ds = a.ds if os.path.isabs(a.ds) else f"{REPO}/{a.ds}"
    client = vlm_client()

    if a.stage == "g3":
        rep = json.load(open(f"{ds}/_gate_report.json"))
        rows = rep["rows"]
        cost = rep.get("summary", {}).get("cost_total", 0.0)
        pend = [r for r in rows if r.get("verdict") == "G2_PASS"]
        print(f"[gate_e2e:g3] ds={ds}  G2_PASS pending {len(pend)} -> G3={a.g3_model}\n")
        for r in pend:
            cost += run_g3(ds, r, client, a.g3_model)
            print(f"  {r['sid'][:42]:42s} -> {r['verdict']}")
        out, summary = write_report(ds, rows, rep["summary"]["g2_model"], a.g3_model, cost)
        print(f"\n=== summary (g3) === PASS {summary['n_pass']}/{summary['n']}  DROP {summary['n_drop']}  "
              f"ERROR {summary['n_error']}\n  cost ${cost:.4f}  ->  saved: {out}")
        return

    dirs = sorted(d for d in glob.glob(f"{ds}/*") if os.path.isdir(d)
                  and os.path.exists(f"{d}/target.mp4"))
    print(f"[gate_e2e:g2] ds={ds}  samples {len(dirs)}  G2={a.g2_model}\n")

    rows, cost = [], 0.0
    for d in dirs:
        res = run_g2(d, client, a.g2_model)
        if res is None:
            print(f"  SKIP {os.path.basename(d)}: no reference views"); continue
        row, g2_ok, ok2, c2 = res
        cost += c2

        row["verdict"] = "ERROR" if not ok2 else ("G2_PASS" if g2_ok else "DROP")
        rows.append(row)
        print(f"  {row['sid'][:42]:42s} G2={'ok ' if g2_ok else 'FAIL'} -> {row['verdict']}")

    out, summary = write_report(ds, rows, a.g2_model, a.g3_model, cost)

    if a.picks_out:
        picks = [r["sid"] for r in rows if r["verdict"] == "G2_PASS"]
        json.dump({"sids": picks}, open(a.picks_out, "w"), indent=1, ensure_ascii=False)
        print(f"  -> G2 passes {len(picks)}: {a.picks_out}")

    print("\n=== summary (g2) ===")
    print(f"  G2 pass {summary['n_g2pass_pending']}/{summary['n']}  "
          f"G2 drop {summary['n_drop']}  ERROR {summary['n_error']}")
    print(f"  cost ${cost:.4f}   ->  saved: {out}")


if __name__ == "__main__":
    main()
