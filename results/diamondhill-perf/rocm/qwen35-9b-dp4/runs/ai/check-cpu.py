import json
import os
import torch
import torch.distributed as dist

from qwen_zero import AllGatherZeroRedundancyOptimizer

torch.set_num_threads(1)
dist.init_process_group("gloo")
rank = dist.get_rank()
reference = [torch.nn.Parameter(torch.arange(n,dtype=torch.bfloat16) / n) for n in (11,5,3)]
candidate = [torch.nn.Parameter(p.detach().clone()) for p in reference]
opt = AllGatherZeroRedundancyOptimizer(candidate, optimizer_class=torch.optim.SGD,
                                       parameters_as_bucket_view=True, lr=0.02)
stock = torch.optim.SGD(reference, lr=0.02)
assert not opt.uses_parameter_allgather
for step in range(3):
    for tc, tr in zip(candidate, reference):
        seed = torch.arange(tr.numel(),dtype=torch.float32) - step + 1
        tr.grad = seed.to(tr.dtype)
        tc.grad = tr.grad.clone()
    norms = torch._foreach_norm([p.grad for p in reference], 2., dtype=torch.float32)
    norm = torch.linalg.vector_norm(torch.stack(norms))
    torch.nn.utils.clip_grads_with_norm_(reference, 1.0, norm)
    assert torch.equal(opt.clip_grad_norm_(candidate, 1.0), norm)
    opt.step()
    stock.step()
    assert all(torch.equal(p, q) for p, q in zip(candidate, reference))
    opt.zero_grad(set_to_none=False)
    stock.zero_grad(set_to_none=False)
dist.barrier()
if rank == 0:
    print(json.dumps(dict(ranks=dist.get_world_size(), updates=3,
                          cpu_broadcast_fallback=True, exact_norms_and_parameters=True)), flush=True)
dist.destroy_process_group()

