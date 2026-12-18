"""CPU-only consistency check for archived predictions, not fresh model inference."""
import argparse, csv, json, math, sys, zipfile
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
LABELS=['EQUIVALENCE','FORWARD_ENTAILMENT','BACKWARD_ENTAILMENT','NEGATIVE_OTHER']
def rows(path):
    with path.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))
def mapping(path,column):
    rr=rows(path); out={r['instance_id']:r[column] for r in rr}
    assert len(rr)==len(out)==660, path
    return out
def probs(path):
    rr=rows(path); out={r['instance_id']:[float(r[l]) for l in LABELS] for r in rr}
    assert len(rr)==len(out)==660,path
    assert all(all(math.isfinite(x) and 0<=x<=1.00001 for x in a) and abs(sum(a)-1)<1e-4 for a in out.values()),path
    return out
def label(a):return LABELS[max(range(4),key=a.__getitem__)]
def wf1(gold,pred):
    n=len(gold); val=0
    for l in LABELS:
        support=sum(x==l for x in gold.values()); predicted=sum(x==l for x in pred.values())
        tp=sum(gold[i]==pred[i]==l for i in gold)
        val+=support*(2*tp/(support+predicted) if support+predicted else 0)
    return val/n
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--reference',type=Path,help='Official English development reference CSV (required for fresh official scoring).')
    args=ap.parse_args()
    e=ROOT/'results/ensemble'; f=ROOT/'results/final_inference'
    gold=mapping(e/'dev_error_analysis.csv','gold')
    arrays={}
    for d in sorted((e/'individual').iterdir()):
        p=probs(d/'dev_probabilities.csv'); pred=mapping(d/'dev_predictions.csv','label')
        assert set(p)==set(gold)==set(pred)
        assert all(label(p[i])==pred[i] for i in p),d
        expected=json.loads((d/'scores.json').read_text())['weighted_f1']
        assert math.isclose(wf1(gold,pred),expected,abs_tol=1e-10),d
        arrays[d.name.replace('__','/')]=p
    assert len(arrays)==17
    info=json.loads((f/'verified_dev.json').read_text()); w=info['weights']
    assert math.isclose(sum(w.values()),1)
    final=mapping(f/'dev_predictions.csv','label'); final_probs=probs(f/'dev_probabilities.csv')
    assert set(final)==set(gold)==set(final_probs)
    for run in w:
        replay=probs(f/(run.replace('/','__')+'_dev.csv'))
        assert set(replay)==set(gold)
        assert all(label(replay[i])==label(arrays[run][i]) for i in gold),run
    for i in gold:
        old=[sum(w[k]*arrays[k][i][j] for k in w) for j in range(4)]
        assert label(old)==final[i]==label(final_probs[i]),i
    assert math.isclose(wf1(gold,final),info['scores']['weighted_f1'],abs_tol=1e-10)
    with zipfile.ZipFile(ROOT/'submission/track1_development_submission.zip') as z:
        assert z.namelist()==['track1_predictions.csv'] and z.testzip() is None
        assert z.read('track1_predictions.csv')==(f/'dev_predictions.csv').read_bytes()
    print('PASS: 17 saved probability files, 660 IDs each, individual and ensemble predicted labels, weighted F1, and submission ZIP.')
    print('Weighted F1:',wf1(gold,final),'accuracy:',sum(gold[i]==final[i] for i in gold)/660)
    print('Saved official metrics:',info['scores'])
    if args.reference:
        from evaluation_functions.scorer import score_files
        for run in arrays:
            d=e/'individual'/run.replace('/','__')
            actual=score_files(args.reference,d/'dev_predictions.csv').to_dict()
            expected=json.loads((d/'scores.json').read_text())
            assert all(math.isclose(actual[k],expected[k],abs_tol=1e-10) for k in info['scores']),run
        actual=score_files(args.reference,f/'dev_predictions.csv').to_dict()
        assert all(math.isclose(actual[k],v,abs_tol=1e-10) for k,v in info['scores'].items())
        print('PASS: official scorer reproduced all three metrics for all 17 individual runs and the final ensemble.')
    else: print('Official SoftCons/HardCons not independently rescored: supply --reference.')
    print('This check does not load model weights or retrain.')
if __name__=='__main__':main()
