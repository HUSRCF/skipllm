"""Single-flight immutable snapshots. All collectives stay on the training thread."""
import copy, fcntl, os, random, time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import torch
import torch.distributed as dist
from qwen_sft_resume import SFTRecovery, checkpoint_io, write_recovery_file, verify_recovery_file

def freeze(x):
    if torch.is_tensor(x):
        src=x.detach()
        if src.is_cuda:
            buf=torch.empty_like(src,device='cpu',pin_memory=True)
            buf.copy_(src,non_blocking=True)
            return buf
        return src.clone()
    if isinstance(x,dict):
        out=type(x)((k,freeze(t)) for k,t in x.items())
        if hasattr(x,'_metadata'):out._metadata=copy.deepcopy(x._metadata)
        return out
    if isinstance(x,tuple):return tuple(freeze(t) for t in x)
    if isinstance(x,list):return [freeze(t) for t in x]
    return copy.deepcopy(x)

class StagedRecovery(SFTRecovery):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.future=None
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='snapshot')
        self.guard=ExitStack()
        self.active_step=None

    def _save_cpu(self, payloads):
        # No device state, collectives, or live tensors inside this worker.
        incoming=self.root/'.incoming'
        result={}
        with (self.root/f'.writer-{self.rank%2}.lock').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX)
            for key,payload in payloads.items():
                result[key]=write_recovery_file(incoming/key,payload)
        for key,rec in result.items():
            rec['readback_seconds']=verify_recovery_file(incoming/key,rec)
        return result

    def save(self, model,optimizer,mask_rng,progress):
        self.poll(force=True)
        self.started=time.monotonic()
        self.active_step=progress['step']
        self.name=f"step-{self.active_step:06d}"
        self.progress=copy.deepcopy(progress)
        def begin():
            self.guard.enter_context(checkpoint_io())
            self.prepare_generation(self.name)
        try:
            self.owner_action(0,begin)
            failure=None
            try:
                with torch.no_grad():
                    payloads={f'rank-{self.rank}.pt':freeze(dict(
                        optimizer=optimizer.optim.state_dict(),torch_cpu_rng=torch.get_rng_state(),
                        torch_device_rng=torch.cuda.get_rng_state(self.device),
                        mask_rng=mask_rng.bit_generator.state,python_rng=random.getstate()))}
                    if self.rank==0:payloads['model.pt']=freeze(model.state_dict())
                    torch.cuda.synchronize(self.device)
            except Exception as exc:
                failure=f'rank {self.rank}: {type(exc).__name__}: {exc}'
            faults=[None]*self.world
            dist.all_gather_object(faults,failure)
            if any(faults):raise RuntimeError(str(faults))
            self.future=self.pool.submit(self._save_cpu,payloads)
            self.snapshot_sec=time.monotonic()-self.started
            if self.rank==0:
                print(f'[I/O] step {self.active_step} immutable CPU snapshot {self.snapshot_sec:.3f}s, two writers queued',flush=True)
        except BaseException:
            self.guard.close()
            raise

    def poll(self,force=False):
        if self.future is None:return None
        if not force:
            done=torch.tensor(int(self.future.done()),dtype=torch.int32,device=self.device)
            dist.all_reduce(done,op=dist.ReduceOp.MIN)
            if not done.item():return None
        try:
            try:
                status=(self.future.result(),None)
            except Exception as exc:
                status=({},f'rank {self.rank}: {type(exc).__name__}: {exc}')
            gathered=[None]*self.world
            dist.all_gather_object(gathered,status)
            faults=[msg for _,msg in gathered if msg]
            if faults:raise RuntimeError('Recovery worker failed: '+str(faults))
            inventory={key:rec['sha256'] for batch,_ in gathered for key,rec in batch.items()}
            self.owner_action(0,lambda:self.publish(self.name,inventory,self.progress))
            elapsed=time.monotonic()-self.started
            if self.rank==0:
                total=sum(rec['bytes'] for batch,_ in gathered for rec in batch.values())
                print(f'[I/O] published step {self.active_step} after {elapsed:.3f}s including compute, {total} bytes verified',flush=True)
            return self.active_step
        finally:
            self.future=None
            self.guard.close()
