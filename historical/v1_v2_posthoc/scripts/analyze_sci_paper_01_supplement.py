"""Approved post-hoc descriptive analyses of existing RQ2 outputs.
No model/experiment imports. Controlled records stay in RAM; only aggregates saved.
"""
import argparse,csv,datetime,hashlib,json,math,statistics,subprocess,sys
from dataclasses import dataclass
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PREP=ROOT/'docs/analysis/SCI_Paper_01_Statistics_and_Supplement_Preparation_20261108'
PLAN=ROOT/'docs/analysis/SCI_Paper_01_Supplementary_Analysis_V1_0_20261108'
SEEDS=(101,211,307,401,509)
BUDGETS=(5,10,15,20,30,50)
METRICS=('precision','recall','token_f1','iou')
FIELDS=('sample_id','model_identity','tau','rationale_eligible','word_evidence_scores','rationale_gold_majority_when_eligible','token_precision_when_applicable','token_recall_when_applicable','token_f1_when_applicable','iou_when_applicable')
class GateError(RuntimeError):pass
def require(ok,message):
    if not ok:raise GateError(message)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def qlinear(xs,q):
    a=sorted(xs);require(bool(a),'Empty descriptive population')
    k=(len(a)-1)*q;l=math.floor(k);r=math.ceil(k)
    return a[l]+(a[r]-a[l])*(k-l)
def describe(xs):
    require(bool(xs),'Empty descriptive population')
    return dict(n=len(xs),mean=statistics.mean(xs),sample_sd=statistics.stdev(xs) if len(xs)>1 else 0.,median=qlinear(xs,.5),p25=qlinear(xs,.25),p75=qlinear(xs,.75),minimum=min(xs),maximum=max(xs))
def overlap(selected,gold):
    require(any(gold),'Empty positive reference')
    expected={i for i,g in enumerate(gold) if g};chosen=set(selected);tp=len(chosen & expected)
    p=tp/len(chosen) if chosen else 0.;r=tp/len(expected)
    return dict(precision=p,recall=r,token_f1=2*tp/(len(chosen)+len(expected)),iou=tp/len(chosen|expected))
def valid_positions(scores):return tuple(i for i,s in enumerate(scores) if s is not None)
def budget_k(m,percent):
    require(m>0 and percent in BUDGETS,'Invalid fixed budget')
    return min(m,max(1,(percent*m+99)//100))
def top_k(scores,percent):
    positions=valid_positions(scores);k=budget_k(len(positions),percent)
    return tuple(sorted(positions,key=lambda i:(-scores[i],i))[:k])
@dataclass(frozen=True)
class Record:
    scores:tuple
    gold:tuple|None
    eligible:bool
    stored:dict

def validate_record(raw,condition):
    # Never use raw text, labels, predictions, words, or other output fields.
    item={k:raw[k] for k in FIELDS if k in raw}
    sid=item.get('sample_id');require(isinstance(sid,str) and bool(sid),'Missing sample identity')
    ident=item.get('model_identity',{})
    require(ident.get('variant')==condition['variant'] and ident.get('reporting_seed')==condition['seed'],'Model variant/seed identity mismatch')
    require(ident.get('checkpoint_sha256')==condition['checkpoint']['sha256'],'Checkpoint identity mismatch')
    require(item.get('tau')==.2,'Original threshold mismatch')
    eligible=item.get('rationale_eligible');require(type(eligible) is bool,'Invalid eligibility')
    scores=item.get('word_evidence_scores');require(isinstance(scores,list) and len(scores)>0,'Missing continuous word scores')
    require(all(s is None or (type(s) in (int,float) and math.isfinite(s) and 0<=s<=1) for s in scores),'Nonfinite or out-of-range score')
    gold=item.get('rationale_gold_majority_when_eligible')
    if eligible:
        require(isinstance(gold,list) and len(gold)==len(scores),'Reference length mismatch')
        require(all(type(g) is int and g in (0,1) for g in gold) and any(gold),'Invalid reference mask')
        require(bool(valid_positions(scores)),'No observable word in eligible record')
    else:require(gold is None,'Unexpected ineligible reference')
    stored={k:item[k] for k in FIELDS[-4:] if k in item}
    return sid,Record(tuple(scores),tuple(gold) if gold is not None else None,eligible,stored)

def compare_populations(reference,current):
    require(reference.keys()==current.keys(),'Record identity set mismatch')
    for sid,a in reference.items():
        b=current[sid]
        require(a.eligible==b.eligible,'Eligibility set mismatch')
        require(a.gold==b.gold and len(a.scores)==len(b.scores),'Word count/reference mismatch')
        require(valid_positions(a.scores)==valid_positions(b.scores),'Observable word positions mismatch')

def write_csv(out,name,rows):
    require(bool(rows),'No aggregate rows')
    with (out/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--execute-approved',action='store_true');args=ap.parse_args()
    require(args.execute_approved,'Explicit approved-analysis flag required')
    approval=json.loads((PLAN/'Approval_Record.json').read_text())
    require(approval['status']=='RESEARCHER_APPROVED','Protocol not approved')
    require(sha(ROOT/approval['original_draft_path'])==approval['original_draft_sha256'],'Reviewed draft changed')
    require(sha(ROOT/approval['approved_copy_path'])==approval['approved_copy_sha256'],'Approved protocol changed')
    plan=json.loads((PREP/'Supplementary_Analysis_Protocol_V1.0_DRAFT.json').read_text())
    require(tuple(plan['budgets_percent'])==BUDGETS,'Budget grid mismatch')
    verification=json.loads((PREP/'E11_Independent_Verification.json').read_text())
    protected={ROOT/b['path']:b['sha256'] for b in verification['source_bindings']}
    protected.update({ROOT/approval['original_draft_path']:approval['original_draft_sha256'],ROOT/approval['approved_copy_path']:approval['approved_copy_sha256']})
    regpath=ROOT/'artifacts/rq2_formal_v1v2_reporting_v1/registrations/rq2_v1_v2_five_seed_formal_test_result_registration_v1.json'
    require(sha(regpath)==protected[regpath],'Registration source identity mismatch')
    reg=json.loads(regpath.read_text());conditions={(c['variant'],c['seed']):c for c in reg['formal_conditions']}
    inputs={(b['variant'],b['seed']):b for b in plan['inputs']}
    require(set(inputs)==set(conditions)=={(v,s) for v in ('V1','V2') for s in SEEDS},'Ten-run input set mismatch')
    for p,h in protected.items():require(sha(p)==h,'Protected aggregate identity mismatch')
    datasets={};identity_report=[];threshold_report=[];stored_checks=0
    for key in sorted(inputs):
        binding=inputs[key];p=ROOT/binding['evidence_path'];h=sha(p);require(h==binding['evidence_sha256'],'Controlled input byte identity mismatch');protected[p]=h
        records={}
        with p.open() as f:
            for line in f:
                raw=json.loads(line);sid,row=validate_record(raw,conditions[key]);del raw
                require(sid not in records,'Duplicate sample identity');records[sid]=row
        require(len(records)==1920,'Expected 1920 records')
        require(sum(r.eligible for r in records.values())==587,'Expected 587 eligible records')
        if datasets:compare_populations(next(iter(datasets.values())),records)
        datasets[key]=records
        metrics={m:[] for m in METRICS}
        for row in records.values():
            if not row.eligible:continue
            chosen=[i for i,s in enumerate(row.scores) if s is not None and s>=.2]
            got=overlap(chosen,row.gold)
            stored_keys=dict(precision='token_precision_when_applicable',recall='token_recall_when_applicable',token_f1='token_f1_when_applicable',iou='iou_when_applicable')
            for m in METRICS:
                metrics[m].append(got[m]);field=stored_keys[m]
                if field in row.stored:
                    value=row.stored[field];require(type(value) in (float,int) and abs(value-got[m])<=1e-10,'Stored per-record overlap mismatch');stored_checks+=1
        accepted=json.loads((ROOT/conditions[key]['accepted_metrics']['path']).read_text())['plausibility']
        for m,xs in metrics.items():
            observed=statistics.mean(xs);target=accepted['token_'+m] if m in ('precision','recall') else accepted[m]
            require(abs(observed-target)<=1e-10,'Original threshold aggregate reconstruction mismatch')
            threshold_report.append(dict(variant=key[0],seed=key[1],metric=m,reconstructed=observed,accepted=target,absolute_error=abs(observed-target),status='PASS'))
        identity_report.append(dict(variant=key[0],seed=key[1],path=binding['evidence_path'],sha256=h,records=1920,eligible=587,identity_and_mapping_status='PASS'))
        print(f'Input and original-threshold gates PASS: {key[0]} seed {key[1]}',flush=True)
    # No A/B outcomes are computed until every input gate has passed.
    lengths=[];hist=[];fixed=[];zero=[];run_lengths={}
    for key,records in datasets.items():
        data={name:[] for name in ['N','M','K','G','G_observed','selected_fraction_all_words','selected_fraction_observable_words','reference_fraction_all_words','reference_fraction_observable_words','reference_unobservable_fraction']}
        bins_all=[0]*20;bins_obs=[0]*20;zero_count=0
        metric_lists={(b,m):[] for b in BUDGETS for m in METRICS};ks={b:[] for b in BUDGETS};ratios={b:[] for b in BUDGETS}
        for row in records.values():
            if not row.eligible:continue
            W=valid_positions(row.scores);N=len(row.scores);M=len(W);G=sum(row.gold);Gobs=sum(row.gold[i] for i in W)
            K=sum(s is not None and s>=.2 for s in row.scores);zero_count+=int(K==0)
            vals=dict(N=N,M=M,K=K,G=G,G_observed=Gobs,selected_fraction_all_words=K/N,selected_fraction_observable_words=K/M,reference_fraction_all_words=G/N,reference_fraction_observable_words=Gobs/M,reference_unobservable_fraction=(G-Gobs)/G)
            for name,x in vals.items():data[name].append(x)
            bins_all[min(19,20*K//N)]+=1;bins_obs[min(19,20*K//M)]+=1
            for b in BUDGETS:
                selected=top_k(row.scores,b);k=budget_k(M,b);require(len(selected)==k,'Fixed-budget count mismatch')
                got=overlap(selected,row.gold);ks[b].append(k);ratios[b].append(k/M)
                for m in METRICS:metric_lists[b,m].append(got[m])
        run_lengths[key]={name:statistics.mean(xs) for name,xs in data.items()}
        run_lengths[key]['zero_evidence_fraction']=zero_count/587
        for name,xs in data.items():lengths.append(dict(variant=key[0],seed=key[1],measure=name,**describe(xs),zero_evidence_fraction=zero_count/587))
        zero.append(dict(variant=key[0],seed=key[1],zero_count=zero_count,eligible=587,zero_evidence_fraction=zero_count/587))
        for denom,bins in [('all_words',bins_all),('observable_words',bins_obs)]:
            for i,count in enumerate(bins):hist.append(dict(variant=key[0],seed=key[1],denominator=denom,bin_left=i/20,bin_right=(i+1)/20,right_inclusive=(i==19),count=count,fraction=count/587))
        for b in BUDGETS:
            vals={m:statistics.mean(metric_lists[b,m]) for m in METRICS}
            fixed.append(dict(variant=key[0],seed=key[1],budget_percent=b,eligible=587,mean_actual_k=statistics.mean(ks[b]),mean_actual_fraction=statistics.mean(ratios[b]),**vals))
    # All summaries use equal run weights, not pooled-token metrics.
    paired_lengths=[];summary_lengths=[]
    for measure in run_lengths['V1',101]:
        for s in SEEDS:paired_lengths.append(dict(measure=measure,seed=s,v1=run_lengths['V1',s][measure],v2=run_lengths['V2',s][measure],delta_v2_minus_v1=run_lengths['V2',s][measure]-run_lengths['V1',s][measure]))
        for v in ('V1','V2'):summary_lengths.append(dict(variant=v,measure=measure,**describe([run_lengths[v,s][measure] for s in SEEDS])))
    lookup={(r['variant'],r['seed'],r['budget_percent']):r for r in fixed};paired=[];summaries=[]
    for b in BUDGETS:
        for m in (*METRICS,'mean_actual_k','mean_actual_fraction'):
            for s in SEEDS:
                a=lookup['V1',s,b][m];c=lookup['V2',s,b][m]
                if m.startswith('mean_actual'):require(abs(a-c)<1e-12,'Paired budget mismatch')
                paired.append(dict(budget_percent=b,metric=m,seed=s,v1=a,v2=c,delta_v2_minus_v1=c-a))
            for v in ('V1','V2'):summaries.append(dict(budget_percent=b,metric=m,series=v,**describe([lookup[v,s,b][m] for s in SEEDS])))
            summaries.append(dict(budget_percent=b,metric=m,series='V2_MINUS_V1',**describe([lookup['V2',s,b][m]-lookup['V1',s,b][m] for s in SEEDS])))
    for p,h in protected.items():require(sha(p)==h,'Protected input changed during analysis')
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out=ROOT/'outputs/supplementary'/('SCI_Paper_01_Length_FixedBudget_V1_0_'+stamp);out.mkdir(parents=True,exist_ok=False)
    for name,rows in [('A_Length_By_Run.csv',lengths),('A_Histogram_By_Run.csv',hist),('A_Zero_Evidence_By_Run.csv',zero),('A_Paired_Run_Means.csv',paired_lengths),('A_Five_Seed_Summary.csv',summary_lengths),('B_Fixed_Budget_By_Run.csv',fixed),('B_All_Paired_Differences.csv',paired),('B_Five_Seed_Summary.csv',summaries),('Original_Threshold_Reconstruction.csv',threshold_report)]:write_csv(out,name,rows)
    result=dict(status='PASS',analysis_type='POST_HOC_DESCRIPTIVE_SUPPLEMENT',protocol_id=approval['protocol_id'],approved_protocol_sha256=approval['approved_copy_sha256'],execution_git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),analysis_script_sha256=sha(Path(__file__)),inputs=identity_report,input_hashes_unchanged=True,stored_per_record_metric_checks=stored_checks,all_populations_and_observable_positions_match=True,original_threshold_aggregate_checks=40,budgets_percent=list(BUDGETS),new_p_values_computed=False,model_loaded=False,training_or_inference=False,original_results_changed=False,raw_text_or_labels_used=False,per_sample_data_exported=False,figures_status='PENDING_AGGREGATE_ONLY_RENDER',output_directory=str(out))
    with (out/'Execution_Report.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print('DESCRIPTIVE_ANALYSIS_PASS');print('OUTPUT_DIRECTORY:',out)
if __name__=='__main__':
    try:main()
    except GateError as e:print('STOPPED_AT_PROTOCOL_GATE:',str(e),file=sys.stderr);sys.exit(2)
    except Exception as e:print('STOPPED:',type(e).__name__,'; no record payload printed',file=sys.stderr);sys.exit(3)
