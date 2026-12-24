"""Independent reanalysis of archived seed summaries. Does not train or score models."""
import csv
from pathlib import Path
from itertools import product
from statistics import mean, stdev
from math import sqrt, isfinite
from scipy import stats

ROOT = Path(__file__).resolve().parent / 'results'
SEEDS = (101,211,307,401,509)
BUDGETS = (5,10,15,20,30,50)
ENDPOINTS = ('Macro-F1','Balanced Accuracy','ROC-AUC','Token-F1','IoU')

def index(filename, keys, expected):
    with (ROOT / filename).open(encoding='utf-8-sig',newline='') as stream:
        rows = list(csv.DictReader(stream))
    lookup = {tuple(row[k] for k in keys): row for row in rows}
    if len(lookup)!=len(rows) or set(lookup)!=set(expected):
        raise ValueError('Duplicated or missing keys in '+filename)
    return lookup

def holm(p):
    out = [0]*len(p)
    high=0.
    for j,k in enumerate(sorted(range(len(p)),key=p.__getitem__)):
        high=max(high, min(1., (len(p)-j)*p[k]))
        out[k]=high
    return out

def values(seq):
    vals=[float(j) for j in seq]
    if not all(isfinite(j) and 0<=j<=1 for j in vals):
        raise ValueError('Invalid metric')
    return vals

def calculate():
    seeds=list(map(str,SEEDS))
    systems=['V1','V2','CTRL-R']
    main=index('main.csv',['Variant','Seed'],product(systems[:2],seeds))
    bud=index('budget.csv',['System','Seed','Budget_percent'],product(systems,seeds,map(str,BUDGETS)))
    if any(int(r['Test N'])!=1920 or int(r['Rationale-eligible N'])!=587 or float(r['tau'])!=0.2 for r in main.values()):
        raise ValueError('Unexpected N or threshold')
    if any(int(r['Eligible_TEST_instances'])!=587 for r in bud.values()):
        raise ValueError('Unexpected budget N')
    t4=[]; pt=[]; pw=[]; t7=[]
    for m in ENDPOINTS:
        a,b=[values(main[v,s][m] for s in seeds) for v in systems[:2]]
        d=[y-x for x,y in zip(a,b)]
        delta=mean(d); sd=stdev(d)
        h=stats.t.ppf(.975,len(d)-1)*sd/sqrt(len(d))
        pt.append(float(stats.ttest_rel(b,a).pvalue))
        if 0 in d or len(set(map(abs,d)))!=len(d):
            raise ValueError('Exact signed-rank check requires distinct nonzero magnitudes')
        pw.append(float(stats.wilcoxon(d,alternative='two-sided',method='exact').pvalue))
        t4.append((m,mean(a),stdev(a),mean(b),stdev(b),delta,sd,delta-h,delta+h,pt[-1],delta/sd))
    t5=list(zip(ENDPOINTS,pt,holm(pt),pw,holm(pw)))
    for m in ('Token_F1','IoU'):
        for k in BUDGETS:
            a,b,c=[mean(values(bud[v,s,str(k)][m] for s in seeds)) for v in systems]
            t7.append((m,k,a,b,c,b-a,b-c))
    t6=[(m,*[mean(values(main[v,s][m] for s in seeds)) for v in systems[:2]]) for m in ('Evidence Precision','Evidence Recall')]
    return t4,t5,t6,t7

if __name__=='__main__':
    for title,rows in zip(['4: metric, V1 mean/SD, V2 mean/SD, delta, SD, CI low/high, p, dz','5: metric, t raw/adjusted, Wilcoxon raw/adjusted','6 (partial): metric, V1, V2','7: metric, budget %, V1, V2, CTRL-R, V2-V1, V2-CTRL-R'],calculate()):
        print('Table',title)
        for row in rows:
            print(', '.join(f'{v:.14g}' if isinstance(v,float) else str(v) for v in row))

def lengths():
    rows=index('length.csv',['system','seed'],product(['V1','V2'],map(str,SEEDS)))
    for field in ['K','selected_fraction_all_words','zero_fraction']:
        for system in ['V1','V2']:
            seq=[float(rows[system,str(seed)][field]) for seed in SEEDS]
            print(f'{field}, {system}, {mean(seq):.14g}, {stdev(seq):.14g}')
    for field in ['G','reference_fraction_all_words']:
        unique={r[field] for r in rows.values()}
        if len(unique)!=1:
            raise ValueError('Inconsistent references')
        print(field, 'human',unique.pop())

if __name__=='__main__':
    print('Table 6 continued: metric, system, mean, sample SD where applicable')
    lengths()

def comparison():
    seeds=list(map(str, SEEDS))
    main=index('main.csv',['Variant','Seed'],product(['V1','V2'],seeds))
    ctrl=index('ctrl_r.csv',['seed'],[(s,) for s in seeds])
    if any(float(row['tau']) != 0.4 for row in ctrl.values()):
        raise ValueError('Unexpected CTRL-R threshold')
    fields=('macro_f1','balanced_accuracy','roc_auc','token_f1','iou')
    for v in ['V1','V2','CTRL-R']:
        scores=[]
        for key,field in zip(ENDPOINTS,fields):
            seq=values(ctrl[s,][field] if v=='CTRL-R' else main[v,s][key] for s in seeds)
            scores.append((mean(seq),stdev(seq)))
        yield v,scores

if __name__=='__main__':
    print('Table 8: system, Macro-F1, balanced accuracy, ROC-AUC (sample SD)')
    for system,scores in comparison():
        print(system,*(f'{m:.6f} ({sd:.6f})' for m,sd in scores[:3]))
        if system in ['CTRL-R','V2']:
            print('Section 5.4:',system,'tau',0.4 if system=='CTRL-R' else 0.2,
                  'Token-F1 and IoU',*(f'{m:.6f}' for m,_ in scores[3:]))
