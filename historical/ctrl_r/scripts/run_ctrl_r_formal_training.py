"""Plan a frozen CTRL-R reporting seed; execution needs single-seed approval."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from trustworthy_hsd.supplementary.ctrl_r.formal_gate import (
    SEEDS,validate_entry_acceptance,validate_single_authorization,validate_advancement)
from trustworthy_hsd.supplementary.ctrl_r.gate import ensure_clean_head
from trustworthy_hsd.supplementary.ctrl_r.runtime import sha256_file
from trustworthy_hsd.supplementary.ctrl_r.receipts import _write_once


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze',required=True,type=Path)
    p.add_argument('--entry-acceptance',required=True,type=Path)
    p.add_argument('--assets',required=True,type=Path)
    p.add_argument('--seed',required=True,type=int,choices=SEEDS)
    p.add_argument('--run-id',required=True)
    p.add_argument('--expected-git-head',required=True)
    p.add_argument('--authorization',type=Path)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--internal-worker',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args(argv)
    acceptance,freeze=validate_entry_acceptance(args.entry_acceptance,args.freeze)
    if not args.execute:
        print(json.dumps({'status':'PLAN_ONLY_NO_FORMAL_TRAINING','seed':args.seed,
            'run_id':args.run_id,'lambda_rat':freeze['selected_lambda_rat'],'tau':freeze['selected_tau'],
            'separate_single_seed_authorization_required':True,
            'preceding_G4_closure_required':args.seed!=101,'test_authorized':False}))
        return 0
    if args.authorization is None:p.error('--execute requires separate concrete --authorization')
    ensure_clean_head(args.expected_git_head)
    approval=json.loads(args.authorization.read_text())
    validate_single_authorization(approval,seed=args.seed,run_id=args.run_id,
        freeze_sha256=sha256_file(args.freeze),entry_acceptance_sha256=sha256_file(args.entry_acceptance),
        git_head=args.expected_git_head)
    validate_advancement(args.seed,approval.get('advancement_binding'),freeze_sha256=sha256_file(args.freeze))
    if not args.internal_worker:
        root=ROOT/'outputs/supplementary/ctrl_r_formal_v1.0';root.mkdir(parents=True,exist_ok=True)
        path=root/f'{args.run_id}.process.log'
        command=[sys.executable,str(Path(__file__).resolve()),*(sys.argv[1:] if argv is None else argv),'--internal-worker']
        with path.open('x') as log:
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
            returncode=child.wait();log.flush();os.fsync(log.fileno())
        terminal=root/args.run_id/('TRAINING_COMPLETE.json' if returncode==0 else 'FAILURE.json')
        _write_once(root/f'{args.run_id}.process_exit.json',{'run_id':args.run_id,
            'actual_child_returncode':returncode,'process_log_sha256':sha256_file(path),
            'terminal_sha256':sha256_file(terminal) if terminal.exists() else None,
            'automatic_retry':False,'automatic_next_condition':False})
        return returncode
    from trustworthy_hsd.supplementary.ctrl_r.formal import execute_single
    result=execute_single(assets=args.assets,freeze_path=args.freeze,
        entry_acceptance=args.entry_acceptance,authorization=args.authorization,run_id=args.run_id,
        seed=args.seed,expected_git_head=args.expected_git_head)
    print(json.dumps(result));return 0

if __name__=='__main__':raise SystemExit(main())
