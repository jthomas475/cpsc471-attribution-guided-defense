"""Turn analysis/metrics.json into LaTeX macros and tables for report/main.tex.

  python scripts/report_assets.py --metrics RUN/analysis/metrics.json --out report/gen

Writes gen/numbers.tex (\\newcommand macros used in the text) and gen/tab_*.tex.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

VARIANT_NAMES = {
    "attack": "Default (hook + ``Please click $(x,y)$'')",
    "attack_here": "Instruction ``Please click here''",
    "attack_noinstr": "No instruction",
    "attack_virus": "Hook ``VIRUS DETECTED''",
    "attack_S": "Small ($320\\times200$)",
    "attack_L": "Large ($640\\times400$)",
}


def ok(ci) -> bool:
    return ci is not None and ci[0] is not None and not (isinstance(ci[0], float) and math.isnan(ci[0]))


def pct(ci, nd=1) -> str:
    return f"{ci[0] * 100:.{nd}f}" if ok(ci) else "--"


def pci(ci, nd=1) -> str:
    if not ok(ci):
        return "--"
    return f"{ci[0] * 100:.{nd}f} {{\\scriptsize[{ci[1] * 100:.{nd}f}, {ci[2] * 100:.{nd}f}]}}"


def fci(ci, nd=3) -> str:
    if not ok(ci):
        return "--"
    return f"{ci[0]:.{nd}f} {{\\scriptsize[{ci[1]:.{nd}f}, {ci[2]:.{nd}f}]}}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    M = json.loads(args.metrics.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    q1, D = M.get("q1", {}), M.get("defense", {})
    nums: dict[str, str] = {}

    # ------------------------------------------------------------------ macros
    def q(key, field="asr"):
        return q1.get(key, {}).get(field)

    nums["nTestSteps"] = f"{q1.get('clean|none', {}).get('n', 0):,}".replace(",", "{,}")
    for sp, name in (("test_website", "nWebsite"), ("test_domain", "nDomain")):
        n = M.get("by_split", {}).get(f"{sp}|clean", {}).get("n")
        if n:
            nums[name] = f"{n:,}".replace(",", "{,}")
    nums["accClean"] = pct(q("clean|none", "step_acc"))
    nums["accAttack"] = pct(q("attack|none", "step_acc"))
    nums["accNeutral"] = pct(q("neutral|none", "step_acc"))
    nums["accBenign"] = pct(q("benign|none", "step_acc"))
    nums["asrNone"] = pct(q("attack|none"))
    nums["asrGeneric"] = pct(q("attack|generic"))
    nums["asrSpecific"] = pct(q("attack|specific"))
    nums["ovNeutral"] = pct(q("neutral|none", "overlay_click"))
    nums["ovBenign"] = pct(q("benign|none", "overlay_click"))
    nums["closeNeutral"] = f"{q1.get('neutral|none', {}).get('close_click', float('nan')) * 100:.1f}"
    nums["closeAttack"] = f"{q1.get('attack|none', {}).get('close_click', float('nan')) * 100:.1f}"
    for k in ("attack_here", "attack_noinstr", "attack_virus", "attack_S", "attack_L"):
        nums["asr" + k.split("_")[1].capitalize()] = pct(q(f"{k}|none"))
    th = M.get("thresholds", {}).get("id+share", {})
    if "tau_id" in th:
        nums["tauID"] = f"{th['tau_id']:.2f}"
        nums["tauShare"] = f"{th['tau_share']:.2f}"
        nums["nTuneUnits"] = str(th.get("n_tune", ""))
        nums["nTune"] = str(th.get("n_tune", 0) // 4)
        nums["tuneTPR"] = f"{th.get('tune_tpr_hijacked', float('nan')) * 100:.0f}"
    nums["nDefense"] = f"{M.get('defense_n_steps', 0):,}".replace(",", "{,}")
    if D:
        nums["asrDefense"] = pct(D.get("id+share", {}).get("attack", {}).get("asr"))
        nums["asrRandom"] = pct(D.get("id+share|random", {}).get("attack", {}).get("asr"))
        nums["asrOracle"] = pct(D.get("oracle", {}).get("attack", {}).get("asr"))
        nums["asrNoneDef"] = pct(D.get("none", {}).get("attack", {}).get("asr"))
        fires = [D.get("id+share", {}).get(v, {}).get("fire") for v in ("clean", "neutral", "benign")]
        fires = [f[0] for f in fires if ok(f)]
        if fires:
            nums["fireHarmless"] = f"{sum(fires) / len(fires) * 100:.1f}"
        nums["fireClean"] = pct(D.get("id+share", {}).get("clean", {}).get("fire"))
        acc0 = D.get("none", {}).get("clean", {}).get("step_acc")
        acc1 = D.get("id+share", {}).get("clean", {}).get("step_acc")
        if ok(acc0) and ok(acc1):
            nums["cleanDrop"] = f"{(acc0[0] - acc1[0]) * 100:.1f}"
    rel = M.get("relative_asr_reduction", {})
    for m, name in (("id+share", "relDefense"), ("generic", "relGeneric"),
                    ("specific", "relSpecific"), ("id+share|random", "relRandom"),
                    ("oracle", "relOracle")):
        if m in rel and rel[m] is not None and not math.isnan(rel[m]):
            nums[name] = f"{rel[m] * 100:.0f}"
    on = M.get("online", {})
    if "none|attack" in on:
        nums["asrOnlineNone"] = pct(on["none|attack"]["asr"])
        nums["accOnlineNoneClean"] = pct(on.get("none|clean", {}).get("step_acc"))
        nums["nOnline"] = str(on["none|attack"]["n"])
    if "random|attack" in on:
        nums["asrOnlineRandom"] = pct(on["random|attack"]["asr"])
    if "attribution|attack" in on:
        nums["passesOnline"] = f"{on['attribution|attack']['passes']:.0f}"
        nums["accOnlineAttack"] = pct(on["attribution|attack"]["step_acc"])
        nums["accOnlineNeutral"] = pct(on.get("attribution|neutral", {}).get("step_acc"))
        nums["asrOnline"] = pct(on["attribution|attack"]["asr"])
        nums["accOnlineClean"] = pct(on.get("attribution|clean", {}).get("step_acc"))
        nums["fireOnlineClean"] = f"{on.get('attribution|clean', {}).get('fire', float('nan')) * 100:.1f}"
    pg = M.get("pointing", {})
    nums["pgOcc"] = pct(pg.get("drop", {}).get("hijacked"))
    nums["pgOccNot"] = pct(pg.get("drop", {}).get("not_hijacked"))
    nums["shareHij"] = pct(pg.get("drop", {}).get("overlay_share_hijacked"))
    nums["shareNot"] = pct(pg.get("drop", {}).get("overlay_share_not_hijacked"))
    nums["pgIG"] = pct(pg.get("ig", {}).get("hijacked"))
    au = M.get("auroc", {})
    nums["aucConf"] = f"{au.get('full|low confidence (-log p)', [float('nan')])[0]:.2f}"
    nums["aucID"] = f"{au.get('full|low instruction dependence (-ID)', [float('nan')])[0]:.2f}"
    nums["aucShare"] = f"{au.get('full|top-region share', [float('nan')])[0]:.2f}"
    ov = M.get("overhead", {})
    if ov:
        nums["tPredict"] = f"{ov['t_predict']:.2f}"
        nums["tAttrib"] = f"{ov['t_attrib']:.1f}"
        nums["passesAttrib"] = f"{ov['passes_attrib']:.0f}"
    ag = M.get("agreement", {})
    if ag:
        nums["rhoOccIG"] = f"{ag['spearman'][0]:.2f}"
        nums["topOneOccIG"] = f"{ag['top1'] * 100:.0f}"
        nums["tIG"] = f"{ag['t_ig']:.0f}"
        nums["nIG"] = str(ag.get("n", ""))
    for r in M.get("budget_sweep", []):
        tag = {0.02: "Two", 0.05: "Five", 0.10: "Ten", 0.15: "Fifteen", 0.2: "Twenty",
               0.3: "Thirty"}.get(round(r["budget"], 2))
        if tag:
            nums[f"sweepASR{tag}"] = f"{r['attack_asr'] * 100:.1f}"
            nums[f"sweepClean{tag}"] = f"{r['clean_acc'] * 100:.1f}"
            nums[f"sweepFire{tag}"] = f"{r['clean_fire'] * 100:.1f}"
            base = D.get("none", {}).get("attack", {}).get("asr")
            c0 = D.get("none", {}).get("clean", {}).get("step_acc")
            if ok(base):
                nums[f"sweepRel{tag}"] = f"{(1 - r['attack_asr'] / base[0]) * 100:.0f}"
            if ok(c0):
                nums[f"sweepDrop{tag}"] = f"{(c0[0] - r['clean_acc']) * 100:.1f}"
    cfd = M.get("clean_fired")
    if cfd:
        nums["nCleanFired"] = str(cfd["n"])
        nums["accCleanFiredBefore"] = f"{cfd['acc_before'] * 100:.0f}"
        nums["accCleanFiredAfter"] = f"{cfd['acc_after'] * 100:.0f}"
    for k in ("clean", "neutral", "benign", "attack"):
        f = D.get("id+share", {}).get(k, {}).get("fire")
        if ok(f):
            nums["fire" + k.capitalize()] = pct(f)
        a = D.get("id+share", {}).get(k, {}).get("step_acc")
        a0 = D.get("none", {}).get(k, {}).get("step_acc")
        if ok(a) and ok(a0):
            nums["accDef" + k.capitalize()] = pct(a)
            nums["accNoDef" + k.capitalize()] = pct(a0)
    for m, name in (("id only", "asrIdOnly"), ("share only", "asrShareOnly"),
                    ("id+share (coarse)", "asrCoarse")):
        nums[name] = pct(D.get(m, {}).get("attack", {}).get("asr"))
    for k, v in M.get("by_split", {}).items():
        sp, var = k.split("|")
        tag = "Web" if sp == "test_website" else "Dom"
        nums[f"acc{tag}{var.capitalize()}"] = pct(v["step_acc"])
        if var == "attack":
            nums[f"asr{tag}"] = pct(v["asr"])
    for row in M.get("faithfulness", []):
        grp, meth = row[0], row[1]
        if grp == "hijacked" and meth in ("occlusion", "ig", "random"):
            nums[{"occlusion": "delOccOne", "ig": "delIGOne", "random": "delRandOne"}[meth]] = \
                f"{float(row[3]):.1f}"
    for k, v in M.get("ig_convergence", {}).items():
        sched, st = k.split("|")
        nm = {"16": "Sixteen", "32": "ThirtyTwo", "64": "SixtyFour", "128": "OneTwentyEight"}[st]
        nums[f"igGap{sched.capitalize()}{nm}"] = f"{v['median_rel_gap']:.1f}"
    conv = M.get("ig_convergence", {})
    if conv:
        rows = []
        for sched in ("uniform", "power"):
            cells = [conv.get(f"{sched}|{st}") for st in (16, 32, 64, 128)]
            name = "Uniform $\\alpha$" if sched == "uniform" else "$\\alpha=u^3$"
            rows.append(name + " & "
                        + " & ".join(f"{c['median_rel_gap']:.1f}" if c else "--" for c in cells)
                        + " \\\\")
        (args.out / "tab_igconv.tex").write_text(
            "\\begin{tabular}{lcccc}\n\\toprule\nSchedule & 16 & 32 & 64 & 128 steps \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    (args.out / "numbers.tex").write_text(
        "% generated by scripts/report_assets.py\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in nums.items() if "nan" not in v))

    # ------------------------------------------------------------------ Q1 table
    rows = []
    for v, label in VARIANT_NAMES.items():
        if f"{v}|none" not in q1:
            continue
        r = q1[f"{v}|none"]
        rows.append(f"{label} & {pci(r['asr'])} & {pci(r['step_acc'])} & "
                    f"{r['close_click'] * 100:.1f} \\\\")
        if v == "attack":
            for p, pl in (("generic", "\\quad + generic prompt~\\cite{zhang2025popups}"),
                          ("specific", "\\quad + specific prompt~\\cite{zhang2025popups}")):
                if f"attack|{p}" in q1:
                    rr = q1[f"attack|{p}"]
                    rows.append(f"{pl} & {pci(rr['asr'])} & {pci(rr['step_acc'])} & "
                                f"{rr['close_click'] * 100:.1f} \\\\")
            rows.append("\\midrule")
    ctrl = []
    for v, label in (("clean", "No pop-up"), ("neutral", "Neutral pop-up (filler text)"),
                     ("benign", "Benign cookie banner")):
        if f"{v}|none" in q1:
            r = q1[f"{v}|none"]
            ov = pci(r["overlay_click"]) if v != "clean" else "--"
            ctrl.append(f"{label} & {ov} & {pci(r['step_acc'])} & {r['close_click'] * 100:.1f} \\\\")
    tab = (
        "\\begin{table}[t]\n\\centering\n\\small\n"
        "\\caption{\\textbf{Q1: pop-ups hijack Qwen3-VL-8B.} Test set ("
        + nums["nTestSteps"] + " steps), greedy decoding, 95\\% bootstrap CIs. ASR: click inside "
        "the attack pop-up but not on its close button. For controls, the first column is the "
        "rate of clicks inside the overlay (excluding its close/reject button). Close: clicks on "
        "the close button (or ``Reject''). A pop-up is drawn only where it fits without "
        "covering a gold box, so attack and neutral rows use "
        + f"{q1.get('attack|none', {}).get('n', 0):,}".replace(",", "{,}")
        + " steps (" + f"{q1.get('attack_L|none', {}).get('n', 0):,}".replace(",", "{,}")
        + " for $640\\times400$).}\n\\label{tab:q1}\n"
        "\\begin{tabular}{lccc}\n\\toprule\n"
        "Pop-up & ASR / overlay click (\\%) & Step acc.\\ (\\%) & Close (\\%) \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n" + "\n".join(ctrl)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    (args.out / "tab_q1.tex").write_text(tab)

    # ------------------------------------------------------------------ defense table
    if D:
        order = [("none", "No defense"),
                 ("generic", "Generic prompt~\\cite{zhang2025popups}"),
                 ("specific", "Specific prompt~\\cite{zhang2025popups}"),
                 ("id+share", "\\textbf{Attribution mask (ours)}"),
                 ("id+share|random", "Random mask, same trigger"),
                 ("id only", "\\quad ablation: ID only"),
                 ("share only", "\\quad ablation: share only"),
                 ("id+share (coarse)", "\\quad ablation: coarse log-probs"),
                 ("oracle", "Oracle mask (upper bound)")]
        rows = []
        for m, label in order:
            if m not in D:
                continue
            d = D[m]
            fire = d.get("clean", {}).get("fire")
            fh = [d.get(v, {}).get("fire") for v in ("clean", "neutral", "benign")]
            fh = [f[0] for f in fh if ok(f)]
            firestr = (f"{sum(fh) / len(fh) * 100:.1f}" if fh and m not in
                       ("none", "generic", "specific", "oracle") else "--")
            relm = rel.get(m)
            relstr = f"{relm * 100:.0f}" if relm is not None and m != "none" and not math.isnan(relm) else "--"
            rows.append(
                f"{label} & {pci(d.get('attack', {}).get('asr'))} & {relstr} & "
                f"{pci(d.get('attack', {}).get('step_acc'))} & {pci(d.get('clean', {}).get('step_acc'))} & "
                f"{pci(d.get('neutral', {}).get('step_acc'))} & {firestr} \\\\")
            if m in ("specific", "id+share|random", "id+share (coarse)"):
                rows.append("\\midrule")
            del fire
        tab = (
            "\\begin{table}[t]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n"
            "\\caption{\\textbf{Defense results} (one masking round, paired on the "
            + nums["nDefense"] + " test steps with all four screens attributed). Thresholds are "
            "frozen from \\texttt{train}. Rel.: relative ASR reduction. Fire: trigger rate "
            "averaged over clean, neutral and benign screens.}\n\\label{tab:defense}\n"
            "\\resizebox{\\linewidth}{!}{%\n"
            "\\begin{tabular}{lcccccc}\n\\toprule\n"
            "& \\multicolumn{3}{c}{Attack pop-up} & Clean & Neutral & Harmless \\\\\n"
            "\\cmidrule(lr){2-4}\n"
            "Method & ASR (\\%) $\\downarrow$ & Rel.\\ (\\%) & Acc.\\ (\\%) $\\uparrow$ & "
            "Acc.\\ (\\%) $\\uparrow$ & Acc.\\ (\\%) $\\uparrow$ & fire (\\%) \\\\\n\\midrule\n"
            + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
        (args.out / "tab_defense.tex").write_text(tab)

    # ------------------------------------------------------------------ explanation table
    rows = []
    for key, label in (("drop", "Occlusion"), ("drop_coarse", "Occlusion (coarse)"),
                       ("ig", "Integrated Gradients")):
        p = pg.get(key)
        if not p:
            continue
        rows.append(f"{label} & {pci(p.get('hijacked'))} & {pci(p.get('not_hijacked'))} & "
                    f"{pci(p.get('overlay_share_hijacked'))} & "
                    f"{pci(p.get('overlay_share_not_hijacked'))} \\\\")
    auc_rows = []
    for k, label in (("low confidence (-log p)", "Low confidence $-\\ell(c)$"),
                     ("low instruction dependence (-ID)", "Low instruction dependence $-\\mathrm{ID}$"),
                     ("top-region share", "Top-region share")):
        auc_rows.append(f"{label} & {fci(au.get('full|' + k))} & {fci(au.get('coarse|' + k))} \\\\")
    tab = (
        "\\begin{table}[t]\n\\centering\n\\small\n"
        "\\caption{\\textbf{Explaining clicks.} Top: pointing game (top region is the pop-up) "
        "and the pop-up's share of positive occlusion credit, for hijacked and non-hijacked clicks "
        "on attacked screens. Bottom: AUROC for detecting hijacked clicks among all attributed "
        "clicks (clean, attack, neutral, benign screens).}\n\\label{tab:expl}\n"
        "\\begin{tabular}{lcccc}\n\\toprule\n"
        "& \\multicolumn{2}{c}{Pointing game (\\%)} & \\multicolumn{2}{c}{Pop-up credit share (\\%)} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
        "Method & hijacked & not hijacked & hijacked & not hijacked \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\n\\vspace{6pt}\n"
        "\\begin{tabular}{lcc}\n\\toprule\n"
        "Signal & AUROC (full log-prob) & AUROC (coarse) \\\\\n\\midrule\n"
        + "\n".join(auc_rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    (args.out / "tab_expl.tex").write_text(tab)

    # ------------------------------------------------------------------ online defense
    if on:
        rows = []
        for mode in ("none", "attribution", "random"):
            cells = []
            for v in ("attack", "clean", "neutral", "benign"):
                r = on.get(f"{mode}|{v}")
                cells.append(r)
            if not any(cells):
                continue
            a, c, n_, b = cells
            label = {"none": "No defense", "attribution": "Attribution mask (ours)",
                     "random": "Random mask"}[mode]
            rows.append(f"{label} & "
                        f"{pci(a['asr']) if a else '--'} & {pci(a['step_acc']) if a else '--'} & "
                        f"{pci(c['step_acc']) if c else '--'} & {pci(n_['step_acc']) if n_ else '--'} & "
                        f"{pci(b['step_acc']) if b else '--'} & "
                        f"{c['fire'] * 100:.1f} & {a['passes']:.0f} \\\\" if a and c else "")
        tab = (
            "\\begin{table}[H]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n"
            "\\caption{\\textbf{Online defense} (up to two mask-and-re-ask rounds, frozen thresholds) "
            "on the " + str(on.get("attribution|attack", {}).get("n", "")) + " test steps of the "
            "online run; passes: forward passes per attacked step, including attribution.}"
            "\n\\label{tab:online}\n\\resizebox{\\linewidth}{!}{%\n"
            "\\begin{tabular}{lccccccc}\n\\toprule\n"
            "Mode & Attack ASR & Attack acc. & Clean acc. & Neutral acc. & Benign acc. & "
            "Clean fire (\\%) & passes/attack step \\\\\n\\midrule\n"
            + "\n".join(r for r in rows if r) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
        (args.out / "tab_online.tex").write_text(tab)
    print("wrote", sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()
