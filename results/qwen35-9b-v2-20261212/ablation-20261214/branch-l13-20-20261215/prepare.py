"""Derive an independent seam prefix and build the branch patch against the signed DP8 version."""
from pathlib import Path
import hashlib, json
D=Path(__file__).resolve().parent
V=D.parents[1]
F=V/'ops-probes'/'code-formal'
C=D/'code'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def require(t):
    if not t:raise ValueError('bad reference')
def sub(s,old,new,n=1):
    require(s.count(old)==n)
    return s.replace(old,new)
def store(p,s):
    if p.exists():require(p.read_text()==s)
    else:p.write_text(s)
require(sha(F/'SHA256SUMS')=='f9b01f1eb1d8541087ef55420e32915bd8398ef4be3ba8e0465758250f79555b')
for line in (F/'SHA256SUMS').read_text().splitlines():
    h,name=line.split()
    require(sha(F/name)==h)
path=V/'schedule-staged/schedule.json'
require(sha(path)=='9a1f11db44f95d7a170bbe9bb187dcbc0835bf1be69fa8be028ab0cdb04ad398')
a=json.loads(path.read_text())
sft=a['sft']['supervision']
seam=sft[1358:1958]
ids=lambda table:{i for row in table for i,j in row}
require(len(seam)==600 and len(ids(seam))==38400 and not ids(seam).intersection(ids(sft[:800])))
require(len(sft)==3916 and all(len(row)==64 for row in sft))
require(len({i for phase in ['seam','sft'] for row in a[phase]['replay'] for i in row})==18064)
a['seam']['supervision']=seam
store(D/'schedule.json',json.dumps(a,separators=(',',':'))+'\n')
store(D/'schedule-check.json',json.dumps(dict(original=sha(path),new=sha(D/'schedule.json'),
      stage1_range='supervision[1358:1958]',seam_unique=38400,overlap_first_800=0,
      replay_unique=18064,sft_steps=3916,stop_after_step=800,stage2_unchanged=a['sft']==json.loads(path.read_text())['sft']),indent=2)+'\n')
# The model stays in seam mode for the replay and router objectives.
s=(F/'qwen_native_multiskip.py').read_text()
s=sub(s,'        self.checkpoint_multi_tail = True','''        self.checkpoint_multi_tail = True
        self.branch_open = False

    def open_branch(self):
        if not self.seam_only or self.route_writer_grad or self.writer_end != 16:
            raise ValueError("Expected a frozen h16 seam")
        self.writer[12:].requires_grad_(True)
        self.middle[:4].requires_grad_(True)
        self.branch_open = True

    def writer_features(self, ids):
        if not self.branch_open:
            return super().writer_features(ids)
        with torch.no_grad():
            h, rotary, positions = self.writer_inputs(ids)
            h = run_layer_range(self.writer[:12], h, rotary, positions)
        h = run_layer_range(self.writer[12:], h, rotary, positions,
                            grad_ckpt=self.training and ids.size(1) > self.long_seq_ckpt_threshold)
        return h, rotary, positions

    def full_middle_features(self, h_w, pos_emb, pos_ids):
        # DDP bucket warm-up and the direct full path need the same active parameters.
        if not self.branch_open:
            return super().full_middle_features(h_w, pos_emb, pos_ids)
        return run_layer_range(self.middle, h_w, pos_emb, pos_ids,
                               grad_ckpt=self.training and h_w.size(1) > self.long_seq_ckpt_threshold)
''')
s=sub(s,'with torch.no_grad() if self.seam_only else nullcontext():','with torch.no_grad() if self.seam_only and not self.branch_open else nullcontext():',2)
(C/'qwen_native_multiskip.py').write_text(s)

p='qwen_native_skip_sft.py'
s=(F/p).read_text()
s=sub(s,'    manifest = verify_sft_inputs(a)\n    device', '''    branch_step = 0
    if a.branch_after_step:
        if not (a.mode == MULTISKIP_MODE and a.seam_only and a.seam_with_math and a.split_replay_ranks
                and a.resume_every and a.pipelined_adamw_gib is not None and a.seam_lr_scale == 1.0
                and 0 < a.branch_after_step < a.max_steps and a.branch_after_step % a.resume_every == 0):
            raise ValueError("Incorrect two-phase seam configuration")
        ptr = a.out / "resume/latest.json"
        if ptr.is_file():
            branch_step = json.loads(ptr.read_bytes())["progress"]["step"]
        if branch_step < a.branch_after_step and a.stop_after_step != a.branch_after_step:
            raise ValueError("Stop and save a full checkpoint before opening the branch")
        if branch_step >= a.branch_after_step and a.stop_after_step is not None:
            raise ValueError("Use the second seam command after the boundary")
    manifest = verify_sft_inputs(a)
    device''')
s=sub(s,'        raw_model.freeze_for_seam()', '''        raw_model.freeze_for_seam()
        if a.branch_after_step and branch_step >= a.branch_after_step:
            raw_model.open_branch()''')
s=sub(s,'    if a.seam_lr_scale != 1.0:', '''    if a.branch_after_step:
        tail = [p for name,p in raw_model.named_parameters() if p.requires_grad
                and name.startswith(("tail.", "norm.", "route."))]
        branch = [p for name,p in raw_model.named_parameters() if name.startswith(("writer.", "middle."))
                  and 12 <= (int(name.split(".")[1]) + (16 if name.startswith("middle.") else 0)) < 20]
        if not branch or set(trainable) != set(tail + (branch if raw_model.branch_open else [])):
            raise RuntimeError("Unexpected trainable seam parameters")
        # ZeRO partitions groups in order. Appending groups preserves every earlier owner.
        groups = [{**g,"lr_scale": scale} for scale,params in [(1.,tail),(.25,branch)]
                  for g in adamw_decay_groups(params, a.weight_decay)]
    elif a.seam_lr_scale != 1.0:''')
s=sub(s,'    if a.mode == MULTISKIP_MODE:\n        design["route_exceedances"]', '''    recovery_optimizer = opt
    if a.branch_after_step:
        from branch_recovery import NamedShard, check_transition
        recovery_optimizer = NamedShard(opt, raw_model, branch_step, a.branch_after_step)
        design.update(branch_after_step=a.branch_after_step, branch_lr_scale=.25,
                      trainable_params=sum(p.numel() for p in tail),
                      branch_trainable_params=sum(p.numel() for p in tail+branch),
                      branch_layers=[13,20], route_writer_grad=False)
        if rank == 0:
            print(f"[branch] open={raw_model.branch_open} trainable={sum(p.numel() for p in trainable)}",flush=True)
    if a.mode == MULTISKIP_MODE:
        design["route_exceedances"]''')
s=sub(s,'resumed = recovery.restore(raw_model, opt, mask_rng)', '''resumed = recovery.restore(raw_model, recovery_optimizer, mask_rng)
        if a.branch_after_step and (resumed or {}).get("step", 0) != branch_step:
            raise RuntimeError("Recovery changed while starting")''')
s=sub(s,'recovery.save(raw_model, opt, mask_rng, {','recovery.save(raw_model, recovery_optimizer, mask_rng, {')
s=sub(s,'        opt.step()\n','''        opt.step()
        if a.branch_after_step:
            check_transition(raw_model, opt, step, a.branch_after_step)
''')
s=sub(s,'if step == 1 or step % a.log_every == 0 or step == total_steps:', 'if step in (1, a.branch_after_step+1) or step % a.log_every == 0 or step == total_steps:')
s=sub(s,'        if a.seam_with_math:\n            cmd.append("--seam-with-math")','''        if a.seam_with_math:
            cmd.append("--seam-with-math")
        if a.branch_after_step:
            cmd.extend(["--branch-after-step",str(a.branch_after_step)])''')
s=sub(s,'    p.add_argument("--seam-only",','''    p.add_argument("--branch-after-step", type=int, default=0)
    p.add_argument("--seam-only",''')
(C/p).write_text(s)
(C/'SHA256SUMS').write_text(''.join(f'{sha(f)}  {f.name}\n' for f in sorted(C.glob('*.py'))))
print((D/'schedule-check.json').read_text())
