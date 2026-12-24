from __future__ import annotations
import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from collections.abc import Iterable, Sequence
from types import MappingProxyType
from typing import Any, Callable
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from trustworthy_hsd.audit.rq2_evidence_evaluator import FROZEN_TAU_CANDIDATES, aggregate_plausibility, collapse_subword_support_to_words, extract_hard_rationale, plausibility_metrics
from trustworthy_hsd.data.frozen_dataset import FrozenDatasetError, FrozenRecord, FrozenDatasetSplit
from trustworthy_hsd.data.model_input import TextClassificationExample, from_frozen_record
from trustworthy_hsd.models.definition_guided_alignment import DefinitionGuidedRobertaV1, RQ1DefinitionGuidedAlignmentConfig
from trustworthy_hsd.models.roberta_baseline import BaselineBatch, RoBERTaDynamicPaddingCollator, load_roberta_baseline
from trustworthy_hsd.models.rq2_evidence_v2 import DefinitionGuidedRobertaV2, RQ2EvidenceV2Config
from trustworthy_hsd.tokenization.rq2_evidence import evidence_tensors_from_metadata, tokenize_rq2_development_example
from trustworthy_hsd.tokenization.roberta import RoBERTaTokenizer, TokenizedTextExample
from trustworthy_hsd.training.backbone_assets import sha256_file
from trustworthy_hsd.training.config import TrainingRunConfiguration
from trustworthy_hsd.training.engine import TorchBestOnlyCheckpointStore, _resolve_engine_device
from trustworthy_hsd.training.optimisation import backward_and_maybe_step, build_frozen_adamw, build_linear_decay_scheduler, calculate_planned_steps
from trustworthy_hsd.training.reproducibility import configure_strict_reproducibility, make_dataloader_generator, seed_worker_from_torch_initial_seed
from trustworthy_hsd.training.rq1_lambda_selection import p03_batch, roc_auc_from_probabilities
from trustworthy_hsd.training.run_control import CheckpointEarlyStoppingState
from trustworthy_hsd.training.skeleton import prepare_main_classification_loss
DATASET="hatexplain"; DEVELOPMENT_SEED=42; REPORTING_SEEDS=(101,211,307,401,509); LAMBDA_ALIGN=.3; LAMBDA_EVI_CANDIDATES=(.1,.3,.5,1.)
@dataclass(frozen=True)
class RQ2DevelopmentConfig:
 lambda_evi:float; seed:int=42; lambda_align:float=.3
 def validate(self):
  if self.seed!=42 or self.seed in REPORTING_SEEDS or self.lambda_align!=.3 or self.lambda_evi not in LAMBDA_EVI_CANDIDATES: raise ValueError("frozen RQ2 development identity mismatch")
@dataclass(frozen=True)
class RQ2DevelopmentBinding:
 package_id:str; train_count:int; validation_count:int; binary_labels:tuple[int,int]; rationale_fields:tuple[str,...]
 @classmethod
 def inspect(cls,root:Path):
  manifest=json.loads((root/"manifests"/"split_manifest.json").read_text()); splits=manifest["summaries"][DATASET]["splits"]
  if splits["train"]["total"]!=15350 or splits["val"]["total"]!=1922: raise ValueError("frozen HateXplain TRAIN/VALIDATION counts mismatch")
  return cls("G2_DATA_BUILD_FROZEN_V1.0",15350,1922,(0,1),("post_tokens","rationale_gold_majority","rationale_mask","rationale_status"))
@dataclass(frozen=True)
class ValidationMetrics:
 macro_f1:float; balanced_accuracy:float; roc_auc:float|None; token_precision:float; token_recall:float; token_f1:float; iou:float; rationale_eligible_count:int
@dataclass(frozen=True)
class DevelopmentResult:
 dataset:str; split_usage:tuple[str,str]; git_head:str; seed:int; lambda_align:float; lambda_evi:float; tau:float; checkpoint_identity:str; metrics:ValidationMetrics; training_completion_status:str; evaluation_completion_status:str
 def validate(self):
  RQ2DevelopmentConfig(self.lambda_evi,self.seed,self.lambda_align).validate()
  if self.dataset!=DATASET or self.split_usage!=("TRAIN","VALIDATION") or self.tau not in FROZEN_TAU_CANDIDATES or self.training_completion_status!="COMPLETED" or self.evaluation_completion_status!="COMPLETED": raise ValueError("invalid completed validation result")
 def to_dict(self): return asdict(self)
def build_development_plan(config,binding):
 config.validate()
 if (binding.package_id,binding.train_count,binding.validation_count,binding.binary_labels)!=("G2_DATA_BUILD_FROZEN_V1.0",15350,1922,(0,1)): raise ValueError("frozen HateXplain identity mismatch")
 return {"dataset":DATASET,"split_usage":["TRAIN","VALIDATION"],"seed":42,"lambda_align":.3,"lambda_evi":config.lambda_evi,"learning_rate":.00003,"v2_source":"src/trustworthy_hsd/models/rq2_evidence_v2.py","evaluator_source":"src/trustworthy_hsd/audit/rq2_evidence_evaluator.py","test_access":False,"execution":"NOT_STARTED"}
def select_development_candidate(results):
 expected={(v,t) for v in LAMBDA_EVI_CANDIDATES for t in FROZEN_TAU_CANDIDATES}
 if len(results)!=36 or {(r.lambda_evi,r.tau) for r in results}!=expected: raise ValueError("complete unique matrix required")
 for item in results: item.validate()
 return sorted(results,key=lambda r:(-r.metrics.token_f1,-r.metrics.iou,-r.metrics.macro_f1,r.lambda_evi,abs(r.tau-.5),r.tau))[0]
def v2_model_type(): return DefinitionGuidedRobertaV2

# RQ2-P2B-PRE executable extension.  It intentionally does not use
# FrozenDatasetAccess because that object validates/loads the whole package.
_DEVELOPMENT_SPLITS = ("train", "val")
class RQ2DevelopmentAccess:
    def __init__(self, root: Path): self.root = Path(root)
    def load(self, split: str) -> FrozenDatasetSplit:
        if split not in _DEVELOPMENT_SPLITS: raise FrozenDatasetError("RQ2 development permits TRAIN or VALIDATION only")
        ids = tuple(x.strip() for x in (self.root/"splits"/f"hatexplain_{split}_ids.txt").read_text().splitlines() if x.strip())
        expected = 15350 if split == "train" else 1922
        if len(ids) != expected or len(set(ids)) != expected: raise FrozenDatasetError("frozen split count mismatch")
        wanted, records = set(ids), {}
        with (self.root/"processed"/"hatexplain.jsonl").open() as stream:
            for line in stream:
                raw = json.loads(line)
                if raw.get("sample_id") in wanted: records[raw["sample_id"]] = FrozenRecord.from_dict(raw, split=split)
        if set(records) != wanted: raise FrozenDatasetError("frozen split membership mismatch")
        return FrozenDatasetSplit(DATASET, split, tuple(records[x] for x in ids))
class _RQ2Tokens(Dataset):
    def __init__(self, examples, tokenizer): self.examples,self.tokenizer=tuple(examples),tokenizer
    def __len__(self): return len(self.examples)
    def __getitem__(self,n): return tokenize_rq2_development_example(self.tokenizer,self.examples[n],max_length=256)
@dataclass(frozen=True)
class RQ2Batch:
    input_ids:torch.Tensor; attention_mask:torch.Tensor; labels:torch.Tensor; dimension_targets:torch.Tensor; dimension_mask:torch.Tensor; rationale_targets:torch.Tensor; evidence_mask:torch.Tensor; sample_ids:tuple; splits:tuple; auxiliary_metadata:tuple
    def to(self,d): return RQ2Batch(self.input_ids.to(d),self.attention_mask.to(d),self.labels.to(d),self.dimension_targets.to(d),self.dimension_mask.to(d),self.rationale_targets.to(d),self.evidence_mask.to(d),self.sample_ids,self.splits,self.auxiliary_metadata)
class RQ2DevelopmentCollator:
    def __init__(self): self.base=RoBERTaDynamicPaddingCollator()
    def __call__(self,examples):
        base=self.base(examples); dt,dm=p03_batch(base.auxiliary_metadata,torch.device("cpu")); rt,em=evidence_tensors_from_metadata(base.auxiliary_metadata,base.input_ids.shape[1]); return RQ2Batch(base.input_ids,base.attention_mask,base.labels,dt,dm,rt,em,base.sample_ids,base.splits,base.auxiliary_metadata)
@dataclass(frozen=True)
class RQ2DevelopmentDataLoaders:
    train:DataLoader; validation:DataLoader; train_examples:tuple; validation_examples:tuple
def build_rq2_development_dataloaders(access,tokenizer,config):
    config.validate()
    if config.dataset != DATASET or config.run_seed != 42: raise ValueError("RQ2 development is HateXplain seed42 only")
    train=tuple(from_frozen_record(x) for x in access.load("train")); val=tuple(from_frozen_record(x) for x in access.load("val"))
    if (len(train),len(val)) != (15350,1922): raise FrozenDatasetError("frozen RQ2 count mismatch")
    common=dict(batch_size=config.per_device_batch_size,num_workers=config.num_workers,collate_fn=RQ2DevelopmentCollator(),worker_init_fn=seed_worker_from_torch_initial_seed if config.num_workers else None)
    return RQ2DevelopmentDataLoaders(DataLoader(_RQ2Tokens(train,tokenizer),shuffle=True,generator=make_dataloader_generator(42),**common),DataLoader(_RQ2Tokens(val,tokenizer),shuffle=False,generator=make_dataloader_generator(42),**common),train,val)
def build_rq2_v2(tokenizer,lambda_evi):
    RQ2DevelopmentConfig(lambda_evi).validate(); return DefinitionGuidedRobertaV2(DefinitionGuidedRobertaV1(load_roberta_baseline(),RQ1DefinitionGuidedAlignmentConfig(.3),tokenizer.tokenizer),RQ2EvidenceV2Config(float(lambda_evi),.3))
def _rq2_forward(model,batch,loss_fn,special_ids):
    return model(input_ids=batch.input_ids,attention_mask=batch.attention_mask,labels=batch.labels,dimension_targets=batch.dimension_targets,dimension_mask=batch.dimension_mask,rationale_targets=batch.rationale_targets,evidence_mask=batch.evidence_mask,classification_loss_fn=loss_fn,special_token_ids=special_ids)
def per_example_evidence_support(token_support, token_evidence_score, attention_mask, row, alignment):
    """Remove only batch padding before the strict per-example evaluator boundary."""
    if token_support.ndim != 3 or token_evidence_score.ndim != 2 or attention_mask.ndim != 2:
        raise ValueError("batched evidence tensors must have [batch, token] structure")
    if not (token_support.shape[:2] == token_evidence_score.shape == attention_mask.shape):
        raise ValueError("batched evidence tensors and attention_mask must share [batch, token]")
    positions = attention_mask[row].bool()
    support, score = token_support[row][positions], token_evidence_score[row][positions]
    if support.shape[0] != len(alignment.word_indices):
        raise ValueError("non-padding token_support length must match rationale alignment")
    return support, score

def _macro_balanced(logits,labels):
    pred=(logits[:,1]>logits[:,0]).long(); recalls=[]; f1=[]
    for c in (0,1):
        tp=((pred==c)&(labels==c)).sum(); fp=((pred==c)&(labels!=c)).sum(); fn=((pred!=c)&(labels==c)).sum(); recalls.append(float(tp/(tp+fn)) if bool(tp+fn) else 0.); f1.append(float(2*tp/(2*tp+fp+fn)) if bool(2*tp+fp+fn) else 0.)
    try: auc=roc_auc_from_probabilities(labels,torch.softmax(logits,-1)[:,1])
    except ValueError: auc=None
    return sum(f1)/2,sum(recalls)/2,auc
def evaluate_rq2_validation(model,loader,tokenizer,loss_fn,device):
    """Validation-only inference and all nine frozen tau values."""
    model.eval(); logits=[]; labels=[]; metrics={tau:[] for tau in FROZEN_TAU_CANDIDATES}
    with torch.no_grad():
      for batch in loader:
        if any(x != "val" for x in batch.splits): raise ValueError("VALIDATION batches only")
        batch=batch.to(device); output=_rq2_forward(model,batch,loss_fn,tokenizer.tokenizer.all_special_ids); logits.append(output["logits"].cpu()); labels.append(batch.labels.cpu())
        for row,m in enumerate(batch.auxiliary_metadata):
          a=m["rq2_rationale_alignment"]; support, score = per_example_evidence_support(output["token_support"], output["evidence_score"], batch.attention_mask, row, a); word=collapse_subword_support_to_words(support,a,token_evidence_score=score)
          for tau in metrics:
            value=plausibility_metrics(extract_hard_rationale(word,tau=tau),rationale_gold_majority=m["rationale_gold_majority"],rationale_eligible=a.rationale_eligible)
            if value is not None: metrics[tau].append(value)
    macro,balanced,auc=_macro_balanced(torch.cat(logits),torch.cat(labels)); return {tau:ValidationMetrics(macro,balanced,auc,(aggregate_plausibility(v).precision if v else 0.),(aggregate_plausibility(v).recall if v else 0.),(aggregate_plausibility(v).token_f1 if v else 0.),(aggregate_plausibility(v).iou if v else 0.),len(v)) for tau,v in metrics.items()}
@dataclass(frozen=True)
class RQ2Candidate:
    lambda_evi:float; run_id:str; output_dir:Path; checkpoint_path:Path
    def validate(self): RQ2DevelopmentConfig(self.lambda_evi).validate()
class RQ2DevelopmentRunner:
    """Real one-candidate path: TRAIN optimizer updates; VALIDATION checkpoint selection."""
    def __init__(self,config,candidate):
        config.validate(); candidate.validate()
        if (config.dataset,config.run_seed,config.run_id,config.output_dir)!=(DATASET,42,candidate.run_id,candidate.output_dir): raise ValueError("candidate configuration mismatch")
        self.config,self.candidate=config,candidate
    def run(self,access,tokenizer):
        configure_strict_reproducibility(42); device=_resolve_engine_device(self.config.device); data=build_rq2_development_dataloaders(access,tokenizer,self.config); model=build_rq2_v2(tokenizer,self.candidate.lambda_evi).to(device); loss_fn=prepare_main_classification_loss(data.train_examples).to(device); optimizer=build_frozen_adamw(model,self.config).optimizer; scheduler=build_linear_decay_scheduler(optimizer,calculate_planned_steps(len(data.train),self.config.gradient_accumulation_steps,self.config.epoch_ceiling)); state=CheckpointEarlyStoppingState(); store=TorchBestOnlyCheckpointStore(self.candidate.checkpoint_path); optimizer.zero_grad(set_to_none=True)
        for epoch in range(1,self.config.epoch_ceiling+1):
          model.train()
          for n,batch in enumerate(data.train,1):
            if any(x != "train" for x in batch.splits): raise ValueError("TRAIN batches only")
            loss=_rq2_forward(model,batch.to(device),loss_fn,tokenizer.tokenizer.all_special_ids)["total_loss"]
            if loss is None or not torch.isfinite(loss): raise RuntimeError("non-finite RQ2 loss")
            backward_and_maybe_step(loss=loss,model=model,optimizer=optimizer,scheduler=scheduler,gradient_accumulation_steps=self.config.gradient_accumulation_steps,microbatch_number=n,is_last_microbatch=n==len(data.train))
          metrics=evaluate_rq2_validation(model,data.validation,tokenizer,loss_fn,device); macro=next(iter(metrics.values())).macro_f1; decision=state.observe(epoch,macro,f"{self.config.run_id}:epoch-{epoch}")
          if decision.improved: store.save_best(model,decision.best_checkpoint_identity)
          if decision.should_stop: break
        identity=state.final_checkpoint_identity(); store.restore_best(model,identity); metrics=evaluate_rq2_validation(model,data.validation,tokenizer,loss_fn,device); rows=tuple(DevelopmentResult(DATASET,("TRAIN","VALIDATION"),_git_head(),42,.3,self.candidate.lambda_evi,tau,identity,value,"COMPLETED","COMPLETED") for tau,value in metrics.items()); self.candidate.output_dir.mkdir(parents=True,exist_ok=True); (self.candidate.output_dir/"development_results.json").write_text(json.dumps([row.to_dict() for row in rows],indent=2,sort_keys=True)+"\n",encoding="utf-8"); return rows,sha256_file(self.candidate.checkpoint_path)
def _git_head():
    import subprocess
    return subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()

def main(argv=None):
    parser=argparse.ArgumentParser(description="RQ2 HateXplain TRAIN+VALIDATION one-candidate development runner")
    parser.add_argument("--frozen-root",type=Path,required=True); parser.add_argument("--output-root",type=Path,required=True)
    parser.add_argument("--lambda-evi",type=float,required=True); parser.add_argument("--device",choices=("cpu","cuda","mps"),required=True); parser.add_argument("--execute",action="store_true")
    args=parser.parse_args(argv); RQ2DevelopmentConfig(args.lambda_evi).validate()
    if not args.execute: raise SystemExit("execution requires explicit --execute")
    run_id=f"rq2-v2-hatexplain-seed-42-lambda-evi-{args.lambda_evi}"; output=args.output_root/f"lambda_evi_{args.lambda_evi}"; candidate=RQ2Candidate(args.lambda_evi,run_id,output,output/"best_checkpoint.pt")
    config=TrainingRunConfiguration(run_id,output,"RoBERTa","FacebookAI/roberta-base","e2da8e2f811d1448a5b465c236feacd80ffbac7b","FacebookAI/roberta-base","e2da8e2f811d1448a5b465c236feacd80ffbac7b",DATASET,42,3e-5,16,2,32,10,"AdamW",.9,.999,1e-8,.01,"LINEAR_DECAY_TO_ZERO",.06,True,2.,1.,"FP32",args.device,0,"STRICT_REPRODUCIBILITY")
    RQ2DevelopmentRunner(config,candidate).run(RQ2DevelopmentAccess(args.frozen_root),RoBERTaTokenizer.from_pretrained()); return 0
if __name__ == "__main__": raise SystemExit(main())
