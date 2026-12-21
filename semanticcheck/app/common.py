from pydantic import BaseModel, Field, field_validator
LABELS=["EQUIVALENCE","FORWARD_ENTAILMENT","BACKWARD_ENTAILMENT","NEGATIVE_OTHER"]
WEIGHTS={"deberta_ce":1/6,"deberta_consistency":1/6,"modernbert_optimized":1/3,"flan_t5_prompt_v2":1/3}
class Pair(BaseModel):
    text1: str=Field(min_length=1,max_length=512)
    text2: str=Field(min_length=1,max_length=512)
    @field_validator("text1","text2")
    @classmethod
    def nonblank(cls,v):
        if not v.strip(): raise ValueError("Phrase cannot be blank")
        return v
def result(probs,model):
    import math
    p=[float(x) for x in probs]
    if len(p)!=4 or any(not math.isfinite(x) or x<0 for x in p) or abs(sum(p)-1)>1e-5: raise ValueError("Invalid probability vector")
    return {"label":LABELS[max(range(4),key=p.__getitem__)],"probabilities":dict(zip(LABELS,p)),"model":model}
