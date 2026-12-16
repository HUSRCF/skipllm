"""P4 fixed 2 x 2035 updates. Load only the signed schedule, never regenerate in workers."""
import json
from teacher_rollouts import digest
SFT_STEPS=4070
BANK = {"fineweb_train_rows": 20000, "replay_sources": {"finemath-4plus": 10000, "fineweb-edu": 10000},
        "replay_fineweb_period": 2}


def load(path, phase, manifest, *, seed, world, batch_math, math_micros, replay_micros, batch_fineweb):
    if phase!="sft" or seed!=3417 or digest(path)!=manifest["p4_schedule_sha256"]:
        raise ValueError("Wrong P4 training schedule or phase")
    plan = json.loads(path.read_text())
    if (seed != plan["seed"] or plan["context"] != manifest["context"]
            or plan["supervision_sha256"] != manifest["sha256"]["math-train-grouped.pt"]
            or plan["replay_bank_shape"] != {k:manifest.get(k) for k in BANK}
            or plan["replay_bank_shape"] != BANK
            or (world,batch_math,math_micros,replay_micros,batch_fineweb) != (4,1,16,1,1)):
        raise ValueError("The frozen schedule requires the registered four-lane data and microbatch recipe")
    stage = plan[phase]
    n = SFT_STEPS
    if len(stage["supervision"])!=n or len(stage["replay"])!=n:
        raise ValueError("A frozen stage has the wrong update count")
    return stage


