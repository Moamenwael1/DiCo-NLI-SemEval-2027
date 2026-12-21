"""Original final-inference methodology, with persistent loaded models."""
import os, json, hashlib
from pathlib import Path
from contextlib import asynccontextmanager
import numpy as np
import torch
from fastapi import FastAPI
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForSeq2SeqLM, PreTrainedTokenizerFast
from app.common import Pair, LABELS, WEIGHTS, result
from threading import Lock
ROOT=Path(os.getenv("MODEL_DIR","/models"))
T5="flan_t5_prompt_v2"
T5_TENSOR="49aee4cfd96d2bd422bfc2068c7bef97f26b2d9f799690ae3582475c4ae904b0"
def prompt(a,b):
    return ("Determine the semantic relationship between two phrases.\n"
        "Choose one of the following labels:\n"
        "equivalent: both phrases entail each other.\n"
        "forward: phrase 1 entails phrase 2, but not the reverse.\n"
        "backward: phrase 2 entails phrase 1, but not the reverse.\n"
        "other: none of the above.\n"
        f"Phrase 1: {a}\nPhrase 2: {b}\nAnswer:")
def tensor_hash(model):
    h=hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        h.update(name.encode()); h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def canonical_order(model,key,path):
    m={int(k):str(v).upper() for k,v in model.config.id2label.items()}
    if set(m.values())==set(LABELS): return [next(k for k,v in m.items() if v==l) for l in LABELS]
    if key=="modernbert_optimized" and (path/"import_complete.json").exists():
        meta=json.loads((path/"import_complete.json").read_text())
        if {int(k):str(v).upper() for k,v in meta["id2label"].items()}!=m: raise ValueError("ModernBERT label mapping mismatch")
        order=meta["canonical_indices"]
        if sorted(order)!=list(range(4)): raise ValueError("Invalid canonical order")
        return order
    if m!={i:f"LABEL_{i}" for i in range(4)}: raise ValueError(f"Unexpected label mapping {m}")
    return list(range(4))
class Ensemble:
    def __init__(self):
        torch.set_num_threads(int(os.getenv("TORCH_THREADS","2")))
        self.device=torch.device(os.getenv("DEVICE","cpu"))
        self.members={}
        self.lock=Lock()
        for key in WEIGHTS:
            p=ROOT/key
            tok=(PreTrainedTokenizerFast if key=="modernbert_optimized" else AutoTokenizer).from_pretrained(str(p),local_files_only=True)
            cls=AutoModelForSeq2SeqLM if key==T5 else AutoModelForSequenceClassification
            model,info=cls.from_pretrained(p,local_files_only=True,output_loading_info=True)
            if info.get("missing_keys") or info.get("mismatched_keys"): raise RuntimeError(f"Incomplete model: {key}")
            order=None if key==T5 else canonical_order(model,key,p)
            if key==T5 and tensor_hash(model)!=T5_TENSOR: raise RuntimeError("T5 tensor hash mismatch")
            self.members[key]=(model.to(self.device).eval(),tok,order)
    @torch.inference_mode()
    def predict(self,a,b):
        with self.lock:
            total=np.zeros(4,dtype=np.float64)
            for key,(model,tok,order) in self.members.items():
                if key==T5:
                    inp=tok([prompt(a,b)],padding=True,truncation=True,max_length=256,return_tensors="pt").to(self.device)
                    cols=[]
                    for target in ["equivalent","forward","backward","other"]:
                        labels=tok(text_target=[target],padding=True,return_tensors="pt").input_ids.to(self.device)
                        mask=labels.ne(tok.pad_token_id)
                        labels=labels.masked_fill(~mask,-100)
                        logits=model(**inp,labels=labels).logits.float().log_softmax(-1)
                        values=logits.gather(-1,labels.masked_fill(~mask,0).unsqueeze(-1)).squeeze(-1)
                        cols.append(values.masked_fill(~mask,0).sum(1))
                    p=torch.stack(cols,dim=1).softmax(1).cpu().numpy()[0]
                else:
                    inp=tok([a],[b],padding=True,truncation=True,max_length=32,return_tensors="pt")
                    if key=="modernbert_optimized": inp.pop("token_type_ids",None)
                    p=model(**{k:v.to(self.device) for k,v in inp.items()}).logits.float().softmax(-1).cpu().numpy()[0][order]
                result(p,key) # validate each vector
                total+=WEIGHTS[key]*p.astype(np.float64)
            return result(total,"ensemble")
@asynccontextmanager
async def lifespan(app):
    app.state.ensemble=Ensemble()
    yield
app=FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None)
@app.get("/health")
def health(): return {"ready":True}
@app.post("/predict")
def predict(pair:Pair): return app.state.ensemble.predict(pair.text1,pair.text2)
