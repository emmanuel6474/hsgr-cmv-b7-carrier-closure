from __future__ import annotations
import argparse
import os
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
EXPERIMENTS={
"cmv":["cmv_b7_tuna_block2048.py","cmv_b7_tuna_highcount.py","one_shot_epitope_retrieval_tuna9.py"],
"qml":["one_click_real_tuna9.py","one_click_qi_quandela.py"],
"photonic":["photonic_wave_particle_decompression_chunk_A.py","photonic_wave_particle_decompression_chunk_B.py","quandela_hom_history_distinguishability.py"],
"ibm":["local_null_causal_decompression_ibm.py","born_lock_claim_grade_ibm.py"]
}
def run(cmd:list[str],timeout:int|None)->int:
    env=os.environ.copy()
    env.setdefault("IBM_QUANTUM_TOKEN","")
    env.setdefault("QUANDELA_TOKEN","")
    env.setdefault("PERCEVAL_TOKEN","")
    env.setdefault("QUANTUM_INSPIRE_TOKEN","")
    env.setdefault("QI_TOKEN","")
    p=subprocess.run(cmd,cwd=ROOT,env=env,timeout=timeout)
    return int(p.returncode)
def main()->int:
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",nargs="?",default="list",choices=["list","figures","cmv","qml","photonic","ibm","all"])
    parser.add_argument("--timeout",type=int,default=0)
    args=parser.parse_args()
    timeout=None if args.timeout==0 else args.timeout
    if args.mode=="list":
        for group,items in EXPERIMENTS.items():
            print(group+":"+",".join(items))
        return 0
    if args.mode=="figures":
        return run([sys.executable,"figures/make_figures.py"],timeout)
    groups=list(EXPERIMENTS) if args.mode=="all" else [args.mode]
    code=0
    for group in groups:
        for script in EXPERIMENTS[group]:
            rc=run([sys.executable,script],timeout)
            print(group,script,rc)
            if rc!=0:
                code=rc
    return code
if __name__=="__main__":
    raise SystemExit(main())
