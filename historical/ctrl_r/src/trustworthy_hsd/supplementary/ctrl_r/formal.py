"""Isolated CTRL-R formal TRAIN/VAL entry; does not reuse development checkpoints."""
from __future__ import annotations
import dataclasses
import datetime
import fcntl
import json
import os
from pathlib import Path
from .runtime import load_train_validation,load_local_model_and_tokenizer,build_ctrl_r_dataloader,sha256_file
from .gate import ROOT,ensure_clean_head
from .formal_gate import validate_entry_acceptance,validate_single_authorization,validate_advancement
from .receipts import _write_once
from .alignment import collapse_scores_to_words
from .development import (configuration as development_configuration,finite_metric,
    move_inputs,validate_batch_split,validation_classification,save_best_checkpoint)


def configuration(output,seed):
    from .formal_gate import SEEDS
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError('Frozen reporting seed required')
    return dataclasses.replace(development_configuration(output),run_seed=seed)


def fixed_validation(model,loader,special_ids,device,seed,tau,output):
    """Single frozen tau; no candidate grid, retuning or TEST data."""
    import torch
    from trustworthy_hsd.audit.rq2_evidence_evaluator import (WordEvidence,
        extract_hard_rationale,plausibility_metrics,aggregate_plausibility)
    from trustworthy_hsd.training.evaluation import binary_macro_f1,predict_two_logit_argmax_with_class0_tie
    from .formal_gate import SEEDS
    if type(seed) is not int or seed not in SEEDS:raise ValueError('Reporting seed required')
    if tau!=.4:raise ValueError('Frozen tau changed')
    model.eval();predictions=[];labels=[];metrics=[]
    with (output/'validation_word_scores.jsonl').open('x') as scores,torch.no_grad():
        for batch,inputs in loader:
            validate_batch_split(batch,'val')
            out=model(**move_inputs(inputs,device),special_token_ids=special_ids)
            pred=predict_two_logit_argmax_with_class0_tie(out['logits']).cpu()
            predictions.append(pred);labels.append(batch.labels)
            for i,metadata in enumerate(batch.auxiliary_metadata):
                a=metadata['rq2_rationale_alignment'];n=len(a.word_indices)
                words=collapse_scores_to_words(out['evidence_score'][i,:n].cpu().tolist(),a.word_indices,
                    len(a.word_tokens),out['valid_token_mask'][i,:n].cpu().tolist())
                scores.write(json.dumps({'sample_id':batch.sample_ids[i],'split':'val','seed':seed,
                    'tau':tau,'rationale_eligible':a.rationale_eligible,'word_scores':words,
                    'predicted_label':int(pred[i]),'gold_label':int(batch.labels[i])},allow_nan=False)+'\n')
                evidence=WordEvidence(a.word_tokens,words,(None,)*len(words),(None,)*len(words),(None,)*len(words))
                metric=plausibility_metrics(extract_hard_rationale(evidence,tau=tau),
                    rationale_gold_majority=metadata.get('rationale_gold_majority'),
                    rationale_eligible=a.rationale_eligible)
                if metric is not None:metrics.append(metric)
        scores.flush();os.fsync(scores.fileno())
    if sum(len(x) for x in labels)!=1922 or len(metrics)!=587:
        raise ValueError('Frozen VAL count/eligible mismatch')
    macro=finite_metric(binary_macro_f1(torch.cat(predictions),torch.cat(labels)))
    aggregate=aggregate_plausibility(metrics)
    return {'scope':'VAL_ONLY_FIXED_TAU_NOT_TEST','seed':seed,'tau':tau,'macro_f1':macro,
        'token_f1':aggregate.token_f1,'iou':aggregate.iou,'records':1922,'eligible':587,
        'candidate_search_performed':False}


def execute_single(*, assets, freeze_path, entry_acceptance, authorization, run_id, seed, expected_git_head):
    """Train one reporting seed only; no TEST, acceptance, registration or locking."""
    import torch
    from trustworthy_hsd.data.model_input import from_frozen_record
    from trustworthy_hsd.tokenization.rq2_evidence import tokenize_rq2_development_example
    from trustworthy_hsd.training.reproducibility import configure_strict_reproducibility
    from trustworthy_hsd.training.optimisation import (build_frozen_adamw, calculate_planned_steps,
        build_linear_decay_scheduler, backward_and_maybe_step)
    from trustworthy_hsd.training.run_control import CheckpointEarlyStoppingState
    ensure_clean_head(expected_git_head)
    acceptance, freeze=validate_entry_acceptance(entry_acceptance,freeze_path)
    lock=acceptance['environment_lock_snapshot']
    approval=json.loads(Path(authorization).read_text())
    validate_single_authorization(approval,seed=seed,run_id=run_id,
        freeze_sha256=sha256_file(freeze_path),entry_acceptance_sha256=sha256_file(entry_acceptance),
        git_head=expected_git_head)
    validate_advancement(seed,approval.get('advancement_binding'),freeze_sha256=sha256_file(freeze_path))
    lambda_rat=freeze['selected_lambda_rat'];tau=freeze['selected_tau']
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    root=ROOT/'outputs/supplementary/ctrl_r_formal_v1.0';root.mkdir(parents=True,exist_ok=True)
    shared_lock=ROOT/'outputs/supplementary/ctrl_r_development_v1.0/.single_condition.lock'
    shared_lock.parent.mkdir(parents=True,exist_ok=True)
    # Fixed project-wide lock prevents concurrent conditions even with different run IDs.
    with shared_lock.open('a') as campaign:
        fcntl.flock(campaign,fcntl.LOCK_EX|fcntl.LOCK_NB)
        output=root/run_id; output.mkdir(exist_ok=False)
        start=_write_once(output/'START.json',{'scope':'CTRL_R_FORMAL_TRAIN_VAL_ONLY',
            'run_id':run_id,'seed':seed,'lambda_rat':lambda_rat,'git_head':expected_git_head,
            'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'freeze_sha256':sha256_file(freeze_path),'tau':tau,
            'entry_acceptance_sha256':sha256_file(entry_acceptance),
            'authorization_sha256':sha256_file(authorization),'automatic_retry':False})
        steps=0; completed_epochs=0
        try:
            configure_strict_reproducibility(seed)
            torch.set_float32_matmul_precision('highest')
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            splits,data_summary=load_train_validation(ROOT/'data/frozen/G2_DATA_BUILD_FROZEN_V1.0')
            model,tokenizer,asset_identity=load_local_model_and_tokenizer(assets,lambda_rat=lambda_rat)
            model.to('cuda'); special=tuple(tokenizer.tokenizer.all_special_ids)
            loaders={}
            for split,records in splits.items():
                examples=[tokenize_rq2_development_example(tokenizer,from_frozen_record(x)) for x in records]
                loaders[split]=build_ctrl_r_dataloader(examples,split=split,seed=seed)
            cfg=configuration(output,seed);cfg.validate()
            _write_once(output/'CONFIGURATION.json',cfg.as_serializable_dict())
            _write_once(output/'PROVENANCE.json',{'assets':asset_identity,'data':data_summary,
                'environment':lock['environment'],'development_source_sha256':lock['source_sha256'],
                'formal_source_sha256':acceptance['source_sha256'],
                'freeze_sha256':sha256_file(freeze_path),'entry_acceptance_sha256':sha256_file(entry_acceptance)})
            optimizer=build_frozen_adamw(model,cfg).optimizer
            def reject_nonfinite_gradients(opt, args, kwargs):
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for group in opt.param_groups for p in group['params']):
                    raise ValueError('Nonfinite gradient: optimizer update refused')
            optimizer.register_step_pre_hook(reject_nonfinite_gradients)
            scheduler=build_linear_decay_scheduler(optimizer,calculate_planned_steps(len(loaders['train']),2,10))
            state=CheckpointEarlyStoppingState();optimizer.zero_grad(set_to_none=True);best_path=None
            with (output/'training_log.jsonl').open('x') as log:
                for epoch in range(1,11):
                    model.train(); loss_sum=0.; seen=0
                    for number,(batch,inputs) in enumerate(loaders['train'],1):
                        validate_batch_split(batch,'train')
                        out=model(**move_inputs(inputs,'cuda'),special_token_ids=special)
                        loss=out['total_loss']
                        if not torch.isfinite(loss):raise ValueError('Nonfinite TRAIN loss')
                        loss_sum+=float(loss.detach())*len(batch.sample_ids);seen+=len(batch.sample_ids)
                        stepped=backward_and_maybe_step(loss=loss,model=model,optimizer=optimizer,
                            scheduler=scheduler,gradient_accumulation_steps=2,microbatch_number=number,
                            is_last_microbatch=number==len(loaders['train']))
                        steps+=int(stepped)
                    if seen!=15350:raise ValueError('Incomplete TRAIN epoch')
                    metric=validation_classification(model,loaders['val'],special,'cuda')
                    identity=f'{run_id}/epoch-{epoch:02d}'
                    decision=state.observe(epoch,metric,identity)
                    if decision.improved:best_path=save_best_checkpoint(model,output,epoch,metric)
                    completed_epochs=epoch
                    log.write(json.dumps({'epoch':epoch,'training_loss_sample_weighted':loss_sum/seen,
                        'validation_macro_f1':metric,'optimizer_steps':steps,'decision':dataclasses.asdict(decision)},allow_nan=False)+'\n')
                    log.flush();os.fsync(log.fileno())
                    if decision.should_stop:break
            if best_path is None:raise ValueError('No accepted best checkpoint')
            digest=sha256_file(best_path)
            saved=torch.load(best_path,map_location='cpu',weights_only=True)
            model.load_state_dict(saved['state_dict']);del saved
            diagnostics=fixed_validation(model,loaders['val'],special,'cuda',seed,tau,output)
            if diagnostics['macro_f1']!=state.best_metric:
                raise ValueError('Best-checkpoint validation metric not reproduced')
            _write_once(output/'FIXED_VALIDATION_DIAGNOSTICS.json',diagnostics)
            result={'status':'FORMAL_TRAINING_COMPLETE_PENDING_ACCEPTANCE',
                'run_id':run_id,'seed':seed,'lambda_rat':lambda_rat,'best_epoch':state.best_epoch,
                'checkpoint_identity':state.final_checkpoint_identity(),'checkpoint_sha256':digest,
                'best_validation_macro_f1':state.best_metric,'optimizer_steps':steps,
                'completed_epochs':completed_epochs,'test_evaluated':False,
                'lambda_tau_frozen':True,'tau':tau,
                'training_accepted':False,'test_accepted':False,'registered':False,'evidence_locked':False,'automatic_next_condition':False}
            _write_once(output/'RESULT.json',result)
            artifacts={p.name:sha256_file(p) for p in output.iterdir() if p.is_file() and p.name!='START.json'}
            _write_once(output/'TRAINING_COMPLETE.json',{'previous_sha256':start,'artifacts':artifacts,
                'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
            return result
        except BaseException as exc:
            _write_once(output/'FAILURE.json',{'previous_sha256':start,'failure_type':type(exc).__name__,
                'optimizer_steps_completed':steps,'epochs_completed':completed_epochs,
                'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'automatic_retry':False})
            raise
