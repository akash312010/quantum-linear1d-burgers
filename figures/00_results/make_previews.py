"""After run_all.m: check that each exported graphic has no text and compile the figure with its overpic labels.

Writes out/preview.tex and out/preview.pdf in every figure folder. Needs pdflatex and the poppler tools (pdftotext,
pdffonts, pdfinfo). overpic_adjust.txt (lines old<TAB>new) holds label positions set by hand.
Run: python make_previews.py [figure folder ...]
"""
import os, subprocess, sys

H = os.path.dirname(os.path.abspath(__file__)); F = os.path.normpath(os.path.join(H, ".."))
FIGS = ["Fig_1D_validation", "Fig_1D_energy", "Fig_1D_postselection", "Fig_2D_accuracy_energy",
        "Fig_2D_resolution", "Fig_resources", "Fig_sampling_noise",
        "Fig_A_validation_nq5", "Fig_1D_longhorizon_supp", "Fig_cost_blocks", "Fig_2D_solution"]
if len(sys.argv) > 1: FIGS = sys.argv[1:]          # only the named figures
PRE = r"""\documentclass{article}
\usepackage[paperwidth=%.2fcm,paperheight=%.2fcm,textwidth=%.2fcm,top=0.6cm,bottom=0.3cm]{geometry}
\usepackage{../../00_kit/qfig}
\qfigsizes{9}{9}
%%\qfiggrid   %% uncomment to show the placement grid
\pagestyle{empty}
\begin{document}
\noindent\input{%s_overpic.tex}
\end{document}
"""
bad = []
for name in FIGS:
    out = os.path.join(F, name, "out"); pdf = os.path.join(out, name + ".pdf")
    if not os.path.exists(pdf): print(f"{name}: not exported"); bad.append(name); continue
    txt = subprocess.run(["pdftotext", pdf, "-"], capture_output=True, text=True).stdout.strip()
    fonts = subprocess.run(["pdffonts", pdf], capture_output=True, text=True).stdout.strip().splitlines()[2:]
    info = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout
    w, h = [float(v) * 2.54 / 72 for v in info.split("Page size:")[1].split("pts")[0].split(" x ")]
    ok = not txt and not fonts
    adj = os.path.join(F, name, "overpic_adjust.txt"); ov = os.path.join(out, name + "_overpic.tex")
    if os.path.exists(adj):
        t = open(ov, encoding="utf-8").read()
        for line in open(adj, encoding="utf-8").read().splitlines():
            if line and not line.startswith("#"):
                old, new = line.split("\t")
                if new not in t:
                    assert t.count(old) == 1, (name, old); t = t.replace(old, new)
        open(ov, "w", encoding="utf-8").write(t)
    open(os.path.join(out, "preview.tex"), "w").write(PRE % (w + 2, h + 1.6, w, name))
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "preview.tex"], cwd=out, capture_output=True, text=True)
    ok = ok and r.returncode == 0 and os.path.exists(os.path.join(out, "preview.pdf"))
    print(f"{name}: {w:.1f} x {h:.1f} cm, text chars {len(txt)}, fonts {len(fonts)}, preview {'OK' if ok else 'FAILED'}")
    if not ok: bad.append(name)
sys.exit(1 if bad else 0)
