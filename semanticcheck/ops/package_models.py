"""Run on your Google Colab with mounted Drive. Select only required inference checkpoints."""
import argparse, zipfile, tempfile, shutil
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("--root",required=True,type=Path)
p.add_argument("--output",required=True,type=Path)
a=p.parse_args()
names=["deberta_ce","deberta_consistency","modernbert_optimized","flan_t5_prompt_v2","baseline"]
with tempfile.TemporaryDirectory() as t:
    staging=Path(t)
    dirs={n:a.root/"models"/n for n in names}
    if not (dirs["flan_t5_prompt_v2"]/"model.safetensors").exists():
        with zipfile.ZipFile(a.root/"FLAN_T5_Prompt_Rescued.zip") as z:
            for m in z.infolist():
                if not (staging/m.filename).resolve().is_relative_to(staging.resolve()):
                    raise RuntimeError("Unsafe ZIP entry")
            z.extractall(staging)
        candidates=list(staging.rglob("model.safetensors"))
        if len(candidates)!=1: raise RuntimeError("Ambiguous T5 rescue")
        dirs["flan_t5_prompt_v2"]=candidates[0].parent
    for key,d in dirs.items():
        required=["logistic_regression.joblib","tfidf_vectorizer.joblib"] if key=="baseline" else ["config.json","model.safetensors","tokenizer_config.json"]
        for file in required:
            if not (d/file).is_file(): raise FileNotFoundError(d/file)
    if a.output.exists(): raise FileExistsError(a.output)
    with zipfile.ZipFile(a.output,"x",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for key,d in dirs.items():
            for f in sorted(d.iterdir()):
                if f.is_file() and (f.suffix in {".json",".txt",".model",".spm",".safetensors",".joblib"}):
                    z.write(f,f"models/{key}/{f.name}")
    print("Model archive:",a.output,"bytes:",a.output.stat().st_size)
