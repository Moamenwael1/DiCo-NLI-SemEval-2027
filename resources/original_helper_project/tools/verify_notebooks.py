"""Static + partial dynamic verification of the notebooks (CPU only, no torch needed).

    python tools/verify_notebooks.py --data-dir <folder with the DiCo-NLI CSVs>

Checks: valid JSON/nbformat-4 layout, every code cell compiles, no undefined names across cells,
label/model/path consistency between notebooks, notebooks 01/02 identical except for the model,
notebook 01/02 cells up to the training cell EXECUTED with a stub for torch (GPU cells cannot run here),
and notebook 03 EXECUTED end-to-end on synthetic run folders created in a throw-away copy of the project
(the synthetic data exists only to exercise the code and is never shipped).
"""
import argparse, ast, builtins, glob, json, os, random, shutil, sys, tempfile, types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = {n: os.path.join(ROOT, "notebooks", n) for n in
      ["01_BERT_Training.ipynb", "02_DeBERTa_Training.ipynb", "03_Official_Evaluation_and_Comparison.ipynb"]}
ok_count = 0


def check(cond, msg):
    global ok_count
    if not cond:
        raise AssertionError("FAIL: " + msg)
    ok_count += 1
    print("PASS:", msg)


def load(name):
    with open(NB[name]) as f:
        return json.load(f)


def code_cells(nb):
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def runnable(src):
    """Drop Colab shell/magic lines (!pip ..., %...)."""
    return "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("!", "%")))


def undefined_names(sources):
    defined, loaded = set(dir(builtins)) | {"display", "get_ipython"}, set()
    for src in sources:
        tree = ast.parse(runnable(src))
        for n in ast.walk(tree):
            if isinstance(n, ast.Name):
                (defined if isinstance(n.ctx, (ast.Store, ast.Del)) else loaded).add(n.id)
            elif isinstance(n, ast.arg):
                defined.add(n.arg)
            elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                defined.add(n.name)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    defined.add((a.asname or a.name).split(".")[0])
            elif isinstance(n, ast.ExceptHandler) and n.name:
                defined.add(n.name)
    return sorted(loaded - defined)


def static_checks():
    for name in NB:
        nb = load(name)
        check(nb["nbformat"] == 4 and all(c["cell_type"] in ("markdown", "code") for c in nb["cells"]), f"{name}: nbformat-4 layout")
        check(all(isinstance(c["source"], list) and "metadata" in c for c in nb["cells"]), f"{name}: cells have source lists + metadata")
        check(all(c.get("outputs") == [] and c.get("execution_count") is None for c in nb["cells"] if c["cell_type"] == "code"),
              f"{name}: no stored outputs (nothing pretends to have been executed)")
        srcs = code_cells(nb)
        for i, s in enumerate(srcs):
            compile(runnable(s), f"{name}[code {i}]", "exec")
        check(True, f"{name}: all {len(srcs)} code cells compile")
        und = undefined_names(srcs)
        check(not und, f"{name}: no undefined names across cells {und}")
        text = json.dumps(nb)
        check("/home/" not in text and "C:\\\\" not in text and "/Users/" not in text, f"{name}: no hardcoded local machine paths")
    a, b = load("01_BERT_Training.ipynb"), load("02_DeBERTa_Training.ipynb")
    ca, cb = code_cells(a), code_cells(b)
    diff = [i for i, (x, y) in enumerate(zip(ca, cb)) if x != y]
    check(len(ca) == len(cb) and len(diff) <= 4, f"01/02 code cells differ only in model-specific cells (cells {diff})")
    t1, t2 = "\n".join(ca), "\n".join(cb)
    check('"bert-base-uncased"' in t1 and '"microsoft/deberta-v3-base"' in t2, "model names set per notebook")
    # label / mapping consistency: notebooks must use the shared module, never re-define labels or the reversal
    for name in NB:
        t = "\n".join(code_cells(load(name)))
        check("FORWARD_ENTAILMENT" not in t.split("DISPLAY")[0].replace("startswith", "") or name.startswith("03"),
              f"{name}: label strings are not re-defined in setup/training code") if name.startswith("0") and not name.startswith("03") else None
    py = "\n".join(open(p).read() for p in glob.glob(os.path.join(ROOT, "src", "*.py")))
    check("NEGATIVE_OTHER" in py and 'reverse_label' in py and "REV_PERM" in py, "src uses the official reverse_label and excludes NEGATIVE_OTHER")


def make_stubs():
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.__version__ = "stub"
    sys.modules["torch"] = torch


def exec_cells(sources, ns, stop_when=None):
    for i, s in enumerate(sources):
        if stop_when and stop_when(s):
            return i
        exec(compile(runnable(s), f"cell{i}", "exec"), ns)
    return len(sources)


def dynamic_training_nb(data_dir):
    """Run notebook 01/02 cells before the training cell with a torch stub (GPU part cannot run here)."""
    for name in ["01_BERT_Training.ipynb", "02_DeBERTa_Training.ipynb"]:
        make_stubs()
        for m in [m for m in sys.modules if m.startswith(("dico_", "evaluation_functions"))]:
            del sys.modules[m]
        os.environ["DICO_DATA_DIR"] = data_dir
        ns = {"__name__": "__main__"}
        srcs = [s.replace("ALLOW_CPU = False", "ALLOW_CPU = True") for s in code_cells(load(name))]
        n = exec_cells(srcs, ns, stop_when=lambda s: "from dico_train import RunConfig" in s)
        check(n == len(srcs) - 3 and ns["SMOKE_TEST"] is True and ns["PROJECT"] == ROOT,
              f"{name}: setup/audit cells executed ({n} cells) with torch stub; SMOKE_TEST defaults to True")
        check(ns["dico_data"].LABELS[3] == "NEGATIVE_OTHER" and set(ns["DATA"]) == {"train_participant", "dev_participant", "dev_reference", "dev_template"},
              f"{name}: data files located (only the 4 allowed files)")
        del sys.modules["torch"]


def dynamic_comparison_nb(data_dir):
    """Execute notebook 03 on synthetic runs in a scratch copy of the project."""
    import numpy as np, pandas as pd
    scratch = tempfile.mkdtemp(prefix="nb03_test_")
    proj = os.path.join(scratch, "dico_nli_colab")
    shutil.copytree(ROOT, proj, ignore=shutil.ignore_patterns("outputs", "__pycache__", ".git"))
    os.makedirs(os.path.join(proj, "outputs"))
    sys.path[:0] = [proj, os.path.join(proj, "src")]
    from dico_data import find_data_files, LABELS
    from dico_scoring import official_score, flat_scores, write_predictions
    D = find_data_files([data_dir])
    ref = pd.read_csv(D["dev_reference"], dtype=str, keep_default_na=False)
    rng = random.Random(0)
    for tag, exp in [("bert", "ce"), ("bert", "cons_lam1"), ("deberta", "ce")]:   # deberta/cons deliberately missing -> NOT RUN
        for seed in (42, 43):
            rd = os.path.join(proj, "outputs", tag, exp, f"seed{seed}")
            os.makedirs(rd)
            labels = [l if rng.random() < 0.75 else rng.choice(LABELS) for l in ref.label]
            pp = os.path.join(rd, "dev_predictions.csv")
            write_predictions(ref.instance_id, labels, pp)
            rep = official_score(D["dev_reference"], pp)
            pd.DataFrame({"epoch": [1, 2, 3], "train_ce": [1.0, .6, .4], "val_loss": [1.1, .8, .7], "dev_loss": [1.2, .9, .8]}).to_csv(os.path.join(rd, "log.csv"), index=False)
            json.dump({"model_tag": tag, "experiment": exp, "seed": seed, "best_epoch": 3, "train_time_sec": 60.0, "selection": "internal_val",
                       "dev_used_for_selection": False, "smoke_test": False, "dev_scores": flat_scores(rep)}, open(os.path.join(rd, "summary.json"), "w"))
    for m in [m for m in sys.modules if m.startswith(("dico_", "evaluation_functions"))]:
        del sys.modules[m]
    sys.path[:] = [p for p in sys.path if not p.startswith(ROOT)]
    os.environ["DICO_DATA_DIR"] = data_dir
    cwd = os.getcwd(); os.chdir(os.path.join(proj, "notebooks"))
    import matplotlib; matplotlib.use("Agg")
    ns = {"__name__": "__main__"}
    try:
        srcs = code_cells(load("03_Official_Evaluation_and_Comparison.ipynb"))
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec_cells(srcs, ns)
        out = buf.getvalue()
    finally:
        os.chdir(cwd)
    t = ns["table"]
    check(len(ns["runs"]) == 6, "nb03: 6 synthetic runs discovered")
    check(ns["per_seed"].mismatch_vs_training_log.max() < 1e-9, "nb03: re-scoring with official scorer reproduces stored scores")
    check((t["Weighted F1"] == "NOT RUN").sum() == 1 and t[t["Weighted F1"] == "NOT RUN"].iloc[0]["Model"].startswith("DeBERTa"),
          "nb03: missing experiment (DeBERTa consistency) is marked NOT RUN, nothing fabricated")
    need = ["Model", "Experiment", "Weighted F1", "SoftCons", "HardCons", "Training time (s)", "Best epoch"]
    check(all(c in t.columns for c in need), "nb03: comparison table has all required columns")
    produced = {os.path.basename(f) for f in glob.glob(os.path.join(proj, "outputs", "comparison", "*"))}
    for f in ["comparison_table.csv", "comparison.json", "per_seed_results.csv", "scores_comparison.png", "confusion_matrices.png",
              "per_class_metrics_mean.csv", "training_curves.png", "consistency_effect.csv"]:
        check(f in produced, f"nb03 wrote {f}")
    check(os.path.exists(os.path.join(proj, "outputs", "comparison", "cli_check_first_run", "scores.txt")), "nb03: official CLI executed")
    shutil.rmtree(scratch)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("DICO_DATA_DIR"))
    a = ap.parse_args()
    static_checks()
    sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]
    dynamic_training_nb(a.data_dir)
    sys.path[:] = [p for p in sys.path if p not in (ROOT, os.path.join(ROOT, "src"))]
    dynamic_comparison_nb(a.data_dir)
    print(f"\n{ok_count} checks passed")
