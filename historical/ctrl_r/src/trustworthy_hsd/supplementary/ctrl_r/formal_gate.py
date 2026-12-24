"""Admission of one CTRL-R reporting seed; does not grant execution authority."""
from __future__ import annotations
import json
from pathlib import Path
import re
from .gate import ROOT, validate_environment_lock
from .runtime import sha256_file
from .contracts import DevelopmentRow, select_validation_candidate

SEEDS = (101, 211, 307, 401, 509)
FORMAL_FILES = (
    'src/trustworthy_hsd/supplementary/ctrl_r/formal_gate.py',
    'src/trustworthy_hsd/supplementary/ctrl_r/formal.py',
    'scripts/run_ctrl_r_formal_training.py',
    'scripts/accept_ctrl_r_formal_entry.py',
)


def bound_json(binding):
    path = (ROOT / binding['path']).resolve()
    if not path.is_relative_to(ROOT) or sha256_file(path) != binding['sha256']:
        raise ValueError('Frozen source binding mismatch')
    return json.loads(path.read_text()) if path.suffix == '.json' else path.read_text()


def validate_freeze(path):
    freeze = json.loads(Path(path).read_text())
    if (freeze.get('schema'), freeze.get('status'), freeze.get('effective')) != (
        'sci_paper_01_ctrl_r_development_selection_freeze_v1', 'FROZEN_APPROVED_BY_RESEARCHER', True):
        raise ValueError('Effective researcher-approved CTRL-R freeze required')
    if type(freeze['effective']) is not bool:
        raise ValueError('Effective flag must be boolean')
    bound_json(freeze['environment_lock'])
    if not freeze.get('researcher_approval', {}).get('instruction'):
        raise ValueError('Researcher approval binding missing')
    if type(freeze['selected_lambda_rat']) is not float or type(freeze['selected_tau']) is not float or (
        freeze['selected_lambda_rat'],freeze['selected_tau']) != (1., .4):
        raise ValueError('Approved parameters changed')
    if freeze['reporting_seeds'] != list(SEEDS) or any(type(s) is not int for s in freeze['reporting_seeds']):
        raise ValueError('Frozen reporting seeds changed')
    draft = bound_json(freeze['draft_binding'])
    table = bound_json(freeze['candidate_table_binding'])
    bound_json(freeze['verification_binding']); bound_json(freeze['protocol_binding'])
    preparation = bound_json(freeze['preparation_binding'])
    selected = select_validation_candidate([DevelopmentRow(**r) for r in table['rows']])
    if (selected.lambda_rat,selected.tau) != (freeze['selected_lambda_rat'],freeze['selected_tau']) or (
        draft['selected_lambda_rat_proposed'],draft['selected_tau_proposed']) != (selected.lambda_rat,selected.tau):
        raise ValueError('Effective choice does not reproduce reviewed selection')
    if freeze['selected_validation_row'] != draft['selected_validation_row']:
        raise ValueError('Selected development provenance changed')
    for name in ('controls','backbone','architecture'):
        if freeze[name] != preparation[name] or freeze[name] != draft[name]:
            raise ValueError('Approved modelling/training controls changed')
    if freeze['fixed_budget_percent_unchanged'] != preparation['fixed_budget_percent']:
        raise ValueError('Fixed budgets changed')
    if freeze['data_identity'] != draft['data_identity']:
        raise ValueError('Data identity changed')
    # Parameter approval itself never grants a training/test operation.
    if any(freeze['execution_authority'].values()):
        raise ValueError('Parameter freeze cannot authorize execution operations')
    return freeze


def formal_source_binding():
    return {p: sha256_file(ROOT / p) for p in FORMAL_FILES}


def validate_entry_acceptance(path, freeze_path):
    record = json.loads(Path(path).read_text())
    if record.get('status') != 'FORMAL_ENTRY_ACCEPTED_NO_FORMAL_TRAINING':
        raise ValueError('Formal entry acceptance missing')
    if record['freeze_sha256'] != sha256_file(freeze_path) or record['source_sha256'] != formal_source_binding():
        raise ValueError('Freeze/formal execution source differs from accepted entry')
    freeze = validate_freeze(freeze_path)
    environment = validate_environment_lock(ROOT / freeze['environment_lock']['path'])
    if record.get('environment_lock_snapshot') != environment:
        raise ValueError('Formal acceptance environment snapshot changed')
    if record.get('real_model_optimizer_steps') != 0 or record.get('training_runs_started') != 0:
        raise ValueError('Interface acceptance must not imply a reporting run')
    return record, freeze


def validate_single_authorization(value, *, seed, run_id, freeze_sha256,
                                  entry_acceptance_sha256, git_head):
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError('Only the five frozen reporting seeds are allowed')
    if not re.fullmatch(r'ctrl-r-formal-seed-(101|211|307|401|509)-attempt-[0-9]{3}',run_id) or f'seed-{seed}-' not in run_id:
        raise ValueError('Formal run ID and reporting seed mismatch')
    required = {'status':'APPROVED_BY_RESEARCHER','scope':'CTRL_R_SINGLE_FORMAL_TRAINING_CONDITION',
        'operation':'TRAIN_VAL_ONLY','seed':seed,'ordinal':SEEDS.index(seed)+1,'run_id':run_id,
        'freeze_sha256':freeze_sha256,'entry_acceptance_sha256':entry_acceptance_sha256,
        'git_head':git_head,'automatic_retry':False,'automatic_next_condition':False,'test_authorized':False}
    if not isinstance(value,dict) or any(value.get(k)!=v for k,v in required.items()):
        raise ValueError('Specific single-seed formal training authorization required')
    if type(value['seed']) is not int or type(value['ordinal']) is not int or any(
        type(value[k]) is not bool for k in ('automatic_retry','automatic_next_condition','test_authorized')):
        raise ValueError('Strict formal authorization types required')
    if not isinstance(value.get('researcher_instruction'),str) or not value['researcher_instruction'].strip():
        raise ValueError('Concrete researcher instruction required')
    return required


def validate_advancement(seed, binding, *, freeze_sha256):
    """Later seeds remain blocked until separately authorized preceding closure.

    No acceptance, registration or lock is manufactured by the training entry.
    Future CTRL-R closure producers must supply these explicit bound receipts.
    """
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError('Unknown reporting seed')
    if seed == SEEDS[0]:
        if binding is not None:
            raise ValueError('First reporting seed has no preceding condition')
        return
    previous = SEEDS[SEEDS.index(seed)-1]
    if binding is None:
        raise ValueError('Previous condition evaluation/registration/lock and advancement approval required')
    record = bound_json(binding)
    if (record.get('status'),record.get('scope'),record.get('from_seed'),record.get('to_seed')) != (
        'APPROVED_BY_RESEARCHER','CTRL_R_FORMAL_ADVANCEMENT',previous,seed):
        raise ValueError('Separate explicit ordinal advancement authorization required')
    if not record.get('researcher_instruction'):
        raise ValueError('Advancement approval text required')
    if record.get('freeze_sha256') != freeze_sha256:
        raise ValueError('Advancement freeze mismatch')
    previous_result = bound_json(record['previous_training_result'])
    if previous_result.get('seed') != previous or previous_result.get('checkpoint_sha256') != record.get('checkpoint_sha256'):
        raise ValueError('Previous training result mismatch')
    receipts = record.get('receipts',{})
    for name,status in [('training_completion_acceptance','ACCEPTED'),('frozen_test_acceptance','ACCEPTED'),
        ('post_evaluation_integrity_audit','PASS'),('result_registration','REGISTERED'),('evidence_lock','EVIDENCE_LOCKED')]:
        if name not in receipts:
            raise ValueError('Incomplete preceding G4 closure')
        receipt = bound_json(receipts[name])
        if (receipt.get('experiment_id'),receipt.get('seed'),receipt.get('status')) != (
            'SCI_PAPER_01_CTRL_R_V1_0',previous,status):
            raise ValueError('Preceding receipt scope/status mismatch')
        if receipt.get('run_id') != previous_result.get('run_id'):
            raise ValueError('Preceding receipt run mismatch')
        if receipt.get('checkpoint_sha256') != record.get('checkpoint_sha256') or not re.fullmatch(
            '[0-9a-f]{64}',str(receipt.get('checkpoint_sha256'))):
            raise ValueError('Preceding receipt checkpoint mismatch')
