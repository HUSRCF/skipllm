"""Keep the local ZeRO owner and AdamW identity across the seam boundary."""
import torch


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


class NamedShard:
    """Adapter only for SFTRecovery's local optimizer save and restore calls."""
    def __init__(self, opt, model, step, boundary):
        self.optim = self
        self.local = opt.optim
        self.rank = opt.rank
        self.step = step
        self.boundary = boundary
        lookup = {id(p): name for name, p in model.named_parameters()}
        self.names = [[lookup[id(p)] for p in group['params']] for group in self.local.param_groups]
        check(len(self.names) == (4 if model.branch_open else 2), 'unexpected parameter layout')
        for i, names in enumerate(self.names):
            prefix = ('writer.', 'middle.') if i >= 2 else ('tail.', 'norm.', 'route.')
            check(all(name.startswith(prefix) for name in names), 'invalid trainable module')

    def state_dict(self):
        return dict(self.local.state_dict(), owner_rank=self.rank, local_names=self.names)

    def load_state_dict(self, src):
        incoming = src['param_groups']
        current = self.local.state_dict()['param_groups']
        n = len(incoming)
        check(src['owner_rank'] == self.rank, 'wrong optimizer rank')
        check(n == (2 if self.step <= self.boundary else 4), 'wrong saved group count')
        check(len(current) == (4 if self.step >= self.boundary else 2), 'wrong target group count')
        check(src['local_names'] == self.names[:n], 'ZeRO owners or parameter order changed')
        indices = set()
        for i, group in enumerate(incoming):
            check(group['params'] == current[i]['params'], 'local optimizer IDs changed')
            for attr in ('lr_scale', 'weight_decay', 'betas', 'eps'):
                check(group[attr] == current[i][attr], 'different group '+attr)
            for j, p in zip(group['params'], self.local.param_groups[i]['params'], strict=True):
                state = src['state'][j]
                indices.add(j)
                check(state['step'].item() == self.step - (self.boundary if i >= 2 else 0),
                      'AdamW counter does not match the checkpoint')
                for name in ('master','exp_avg','exp_avg_sq'):
                    t = state[name]
                    check(t.shape == p.shape and t.dtype == torch.float32, 'bad FP32 state')
        check(set(src['state']) == indices, 'unexpected optimizer entries')
        # The new decay and no-decay groups have no state until their first gradient.
        self.local.load_state_dict(dict(state=src['state'],param_groups=incoming+current[n:]))
        for i, group in enumerate(self.local.param_groups):
            for slot, p in enumerate(group['params']):
                state = self.local.state.get(p)
                if i >= n:
                    check(not state, 'new branch inherited stale moments')
                else:
                    check(state['master'].dtype == torch.float32, 'master lost precision')
                    if self.step == self.boundary:
                        # Verify every restored FP32 value against the original rank file.
                        j = incoming[i]['params'][slot]
                        for key in ('master','exp_avg','exp_avg_sq'):
                            check(torch.equal(state[key].cpu(),src['state'][j][key]), 'state mismatch')
        print(f'[branch] rank={self.rank} verified {len(indices)} Adam states at {self.step}, groups {n}->{len(current)}',flush=True)

def check_transition(model, opt, step, boundary):
    """Check both sides receive gradients and the frozen hidden path stays frozen."""
    if step in (boundary, boundary+1):
        check(not model.route_writer_grad, 'BCE must not backpropagate through h16 in either seam phase')
        for module in (model.embed_tokens, model.lm_head, model.writer[:12], model.middle[4:]):
            check(all(p.grad is None and not p.requires_grad for p in module.parameters()), 'frozen layer gradient')
        for module in (model.writer[12:],model.middle[:4]):
            params = list(module.parameters())
            if step == boundary:
                check(all(not p.requires_grad and p.grad is None for p in params), 'early branch gradient')
            else:
                check(all(p.grad is not None for p in params), 'missing branch gradients')
                norms = torch.stack(torch._foreach_norm([p.grad for p in params],2.,dtype=torch.float32))
                check(torch.isfinite(norms).all().item() and norms.max().item()>0, 'invalid branch gradients')
    if step == boundary+1:
        for i,g in enumerate(opt.optim.param_groups):
            for p in g['params']:
                check(opt.optim.state[p]['step'].item() == (1 if i >= 2 else step),'incorrect first step')
        print(f'[branch] gradient and step checks passed on rank {opt.rank}',flush=True)
