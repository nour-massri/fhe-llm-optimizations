"""Replan one stage of a plan_round capture with an edited entry map (debugging an infeasible stage in seconds).

    python spec_perseus/plan_one.py --graphs graphs/e2e_mbpp_235_r2 --vrecipe bootstrap_placements/spec_mbpp_235_inst \
        --arecipe bootstrap_placements/llama_tfhe_argmax_vrt --stage 95 --set 3=34,2 --set 5=44,2
Prints the planner's summary line or its last error lines; writes into a scratch plan dir.
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.getcwd(), "python"))
from perseus.examples.llama.plan_round import MAKE_PLAN_DEFAULTS, ONEHOT_STAGES, floor_zero_mags, plan_cmd  # noqa: E402
from perseus.examples.llama.planned_round import renamed, stage_group  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", required=True)
    ap.add_argument("--vrecipe", required=True)
    ap.add_argument("--arecipe", required=True)
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--set", action="append", default=[], help="<input #>=<level>,<deg>")
    ap.add_argument("--env", action="append", default=[], help="extra planner env KEY=VALUE")
    ap.add_argument("--keep", type=int, action="append", default=[], help="output # (0-based) to force a refresh at")
    a = ap.parse_args()
    graphs = os.path.abspath(a.graphs)
    st = next(s for s in json.load(open(os.path.join(graphs, "stages.json")))["stages"] if s["i"] == a.stage)
    g = stage_group(st["label"])
    rec = dict(kv.split("=", 1) for kv in shlex.split(plan_cmd(a.vrecipe if g == "v" else a.arecipe)["recipe"])
               if "=" in kv and kv[0].isupper())
    rec["PLAN_PCMM_STAMPS"] = os.path.join(graphs, "pcmm_stamps.json")
    rec.pop("PLAN_ENTRY_MAP", None)
    emap = json.load(open(os.path.join(graphs, "_plan", f"stage_{a.stage}", "entry_map.json")))
    for s in a.set:
        k, v = s.split("=")
        emap[k] = [int(x) for x in v.split(",")]
    tmp = tempfile.mkdtemp(prefix=f"plan1_{a.stage}_", dir=os.path.join(graphs, "_plan"))
    bd = os.path.join(tmp, f"block_{a.stage}")
    os.makedirs(bd)
    nodes = json.load(open(os.path.join(graphs, f"block_{a.stage}", "graph.json")))["nodes"]
    if st["label"] in ONEHOT_STAGES:
        nodes, _ = floor_zero_mags(nodes)
    json.dump({"version": 2, "nodes": renamed(nodes, [x[0] for x in st["inputs"]])}, open(os.path.join(bd, "graph.json"), "w"))
    for stamp in ("capture_env.json", "capture_config.json", "rot_steps.json"):
        p = os.path.join(graphs, stamp)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(tmp, stamp))
            shutil.copy(p, os.path.join(bd, stamp))
    em = os.path.join(tmp, "entry_map.json")
    json.dump(emap, open(em, "w"))
    out_name = os.path.basename(tmp)
    env = {**os.environ, **MAKE_PLAN_DEFAULTS, **rec, "PLAN_ENTRY_MAP": em, "PYTHON": sys.executable,
           "GRAPH_DIR": tmp, "OUT_NAME": out_name, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": os.path.join(os.getcwd(), "python"),
           **dict(kv.split("=", 1) for kv in a.env)}
    if a.keep:
        keep = os.path.join(tmp, "keep")
        os.makedirs(keep)
        names = [st["outs"][j].removesuffix("_auto_bootstrapped") for j in a.keep]
        json.dump({"placements": [{"target_var": v} for v in names]}, open(os.path.join(keep, f"block_{a.stage}_placement.json"), "w"))
        env["PLAN_KEEP_PLACEMENTS"] = keep
    r = subprocess.run(["bash", "python/perseus/plan/run_bootstrap_all_blocks.sh"], env=env, capture_output=True, text=True)
    place = os.path.join("bootstrap_placements", out_name, f"block_{a.stage}_placement.json")
    if r.returncode == 0 and os.path.exists(place):
        s = json.load(open(place))["summary"]
        print(f"OK stage {a.stage}: {s.get('total_bootstraps')} refreshes, exit {s.get('exit_level')}/d{s.get('exit_deg')}")
        fl, fd = s["final_named_levels"], s["final_named_degs"]
        for j, o in enumerate(st["outs"]):
            k = o.removesuffix("_auto_bootstrapped")
            print(f"  out {j} {o}: {fl.get(k)}/d{fd.get(k)}" + ("  (kept)" if j in a.keep else ""))
    else:
        err = [ln for ln in (r.stdout + r.stderr).splitlines() if "Infeasible" in ln or "violated" in ln or "over-budget" in ln]
        print(f"FAIL stage {a.stage}:", *(err[-3:] or (r.stdout + r.stderr).splitlines()[-5:]), sep="\n  ")
    shutil.rmtree(os.path.join("bootstrap_placements", out_name), ignore_errors=True)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
