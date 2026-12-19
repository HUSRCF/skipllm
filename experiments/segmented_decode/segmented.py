"""Decode Qwen3.5 cycles using stable GDN cache storage and variable-length eager SDPA.

Every captured region has fixed addresses. KV append + native SDPA stay outside
capture, so layers see exactly their own sparse history, with no zero padding.
Only the integer route index crosses to the CPU at the Writer exit. A skipped cycle never
executes a cache write. All prefill work is performed by the original model.
"""
import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
from transformers.integrations.sdpa_attention import sdpa_attention_forward

class Segment:
    def __init__(self, fn, capture):
        self.fn=fn
        self.graph=None
        if capture:
            if torch.cuda.current_stream()==torch.cuda.default_stream():
                raise RuntimeError('Graph capture must run on a side stream')
            g=torch.cuda.CUDAGraph()
            g.capture_begin()
            try:
                self.outputs=fn()
            finally:
                g.capture_end()
            self.graph=g

    def run(self):
        if self.graph is None:
            return self.fn()
        self.graph.replay()
        return self.outputs

class Cycle:
    def __init__(self, runner, layers):
        self.r=runner
        self.gdn=tuple(layers[:-1])
        self.fa=layers[-1]
        if not all(l.layer_type=='linear_attention' for l in self.gdn) or self.fa.layer_type!='full_attention':
            raise ValueError('Expected GDN blocks followed by attention')
        att=self.fa.self_attn
        self.width=att.q_proj.out_features//2
        self.att_out=runner.h.new_zeros((runner.batch,1,self.width))

    def before_attention(self):
        r=self.r
        h=r.h
        for block in self.gdn:
            h=block(h,position_embeddings=r.rotary,attention_mask=None,position_ids=r.position,past_key_values=r.gdn_cache)
        x=self.fa.input_layernorm(h)
        a=self.fa.self_attn
        shape=(r.batch,1,-1,a.head_dim)
        q,gate=torch.chunk(a.q_proj(x).view(r.batch,1,-1,2*a.head_dim),2,dim=-1)
        q=a.q_norm(q.view(shape)).transpose(1,2)
        k=a.k_norm(a.k_proj(x).view(shape)).transpose(1,2)
        v=a.v_proj(x).view(shape).transpose(1,2)
        q,k=apply_rotary_pos_emb(q,k,*r.rotary)
        # A live copy is needed when the next segment reuses the hidden buffer.
        return h,q,k,v,gate.reshape(r.batch,1,-1)

    def after_attention(self):
        residual,_,_,_,gate=self.args
        a=self.fa.self_attn
        x=residual+a.o_proj(self.att_out*torch.sigmoid(gate))
        self.r.h.copy_(x+self.fa.mlp(self.fa.post_attention_layernorm(x)))

    def run(self, build=False, capture=False):
        if build:self.first=Segment(self.before_attention,capture)
        self.args=self.first.run()
        _,q,k,v,_=self.args
        a=self.fa.self_attn
        k,v=self.r.cache.update(k,v,a.layer_idx)
        result,_=sdpa_attention_forward(a,q,k,v,None,dropout=0.0,scaling=a.scaling)
        self.att_out.copy_(result.reshape_as(self.att_out))
        if build:self.second=Segment(self.after_attention,capture)
        self.second.run()

class LinearRun:
    """The end of L1–18 and the L21 boundary need a GDN-only segment."""
    def __init__(self, runner, layers):
        self.r = runner
        self.layers = tuple(layers)
        if any(l.layer_type != 'linear_attention' for l in layers):
            raise ValueError('Unsupported partial segment')

    def forward(self):
        r = self.r
        h = r.h
        for block in self.layers:
            h = block(h, position_embeddings=r.rotary, attention_mask=None,
                      position_ids=r.position, past_key_values=r.gdn_cache)
        r.h.copy_(h)

    def run(self, build=False, capture=False):
        if build:
            self.segment = Segment(self.forward, capture)
        self.segment.run()


def split_region(runner, layers):
    segments = []
    start = 0
    for end, layer in enumerate(layers, 1):
        if layer.layer_type == 'full_attention':
            segments.append(Cycle(runner, layers[start:end]))
            start = end
    if start < len(layers):
        segments.append(LinearRun(runner, layers[start:]))
    return segments


class Decoder:
    """One decoder per model, batch width and stream. Fixed depths also support B>1."""
    def __init__(self,model,example,thresholds=None,*,capture=True):
        if model.training or torch.is_grad_enabled():
            raise RuntimeError('Inference mode is required')
        if model.config._attn_implementation!='sdpa':raise ValueError('This backend requires SDPA')
        self.model=model
        self.batch=example.shape[0]
        self.dynamic=model.is_dynamic
        if self.dynamic and (model.writer_end,model.tail_start) not in ((12,21),(16,28)):
            raise ValueError('Unsupported skip boundaries')
        layers=(list(model.writer)+list(model.middle)+list(model.tail)) if self.dynamic else list(model.layers)
        if len(layers) not in (18,24,32):raise ValueError('Unexpected model depth')
        self.position=example.new_zeros((1,1))
        self.token=example.new_zeros((self.batch,1))
        self.h=model.embed_tokens.weight.new_zeros((self.batch,1,model.embed_tokens.weight.shape[1]))
        self.taus=None
        if thresholds is not None:
            if not self.dynamic or self.batch!=1:raise ValueError('Online routing needs one dynamic stream')
            self.taus=torch.tensor(thresholds,dtype=torch.float32,device=example.device)
            if self.taus.numel()!=model.route[-1].out_features:raise ValueError('Threshold arity')
        self.writer = split_region(self, list(model.writer) if self.dynamic else layers)
        self.middle = split_region(self, list(model.middle)) if self.dynamic else []
        self.tail = split_region(self, list(model.tail)) if self.dynamic else []
        self.multigear = self.dynamic and model.route[-1].out_features == 3
        if self.multigear and (len(self.middle) != 3 or model.short_depth != 20):
            raise ValueError('Expected three four-layer middle blocks')
        self.cycles = self.writer + self.middle + self.tail
        self.gdn_cache=model.make_cache()
        model.prefill_and_first_token(example,self.gdn_cache)
        self.linear=[l.linear_attn.layer_idx for l in layers if l.layer_type=='linear_attention']
        self.graphs=capture
        # Warm all kernels before capture. Reset again before serving the first prompt.
        self.reset(example)
        self._build(False)
        if capture:
            self.reset(example)
            torch.cuda.synchronize()
            self._build(True)
            torch.cuda.synchronize()
        self.reset(example)

    def _start(self):
        x=self.model.embed_tokens(self.token)
        self.h.copy_(x)
        return self.model.rotary_emb(x,self.position)

    def _route(self):
        s=self.model.route(self.h[:,-1]).float()[0]
        passed=(s>self.taus).int()
        if self.taus.numel()==1:return len(self.middle)*passed[0],s
        return passed[0]*(1+passed[1]*(1+passed[2])),s

    def _finish(self):
        y=self.model.logits(self.model.norm(self.h))
        self.token.copy_(y[:,-1].argmax(-1,keepdim=True))
        self.position.add_(1)
        return y

    def _build(self,capture):
        self.start=Segment(self._start,capture)
        self.rotary=self.start.run()
        for j,c in enumerate(self.cycles):
            c.run(True,capture)
            if j+1==len(self.writer) and self.taus is not None:
                self.route=Segment(self._route,capture)
                self.route.run()
        self.finish=Segment(self._finish,capture)
        self.finish.run()

    def reset(self,ids):
        if ids.shape[0]!=self.batch or ids.ndim!=2 or not ids.shape[1]:raise ValueError('Bad prompt')
        self.cache=self.model.make_cache()
        logits=self.model.prefill_and_first_token(ids,self.cache)
        self.token.copy_(logits[:,-1].argmax(-1,keepdim=True))
        self.position.fill_(ids.shape[1])
        for i in self.linear:
            src=self.cache.layers[i]
            dst=self.gdn_cache.layers[i]
            dst.conv_states.copy_(src.conv_states)
            dst.recurrent_states.copy_(src.recurrent_states)
        return self.token

    def step(self,forced=None):
        self.rotary=self.start.run()
        scores=None
        if self.dynamic:
            for cycle in self.writer:cycle.run()
            if forced is None:
                if self.taus is None:raise ValueError('Missing threshold or forced depth')
                count,scores=self.route.run()
                groups=int(count.item())
            elif self.multigear:
                if forced not in (20,24,28,32):raise ValueError('Bad depth')
                groups=(forced-20)//4
            else:
                if forced not in (self.model.short_depth, self.model.full_depth):
                    raise ValueError('Binary routing requires one of the two endpoint depths')
                groups = len(self.middle) if forced == self.model.full_depth else 0
            for cycle in self.middle[:groups]:cycle.run()
            for cycle in self.tail:cycle.run()
            depth = (20+4*groups if self.multigear else
                     self.model.full_depth if groups else self.model.short_depth)
        else:
            if forced is not None and forced!=self.model.full_depth:raise ValueError('Bad fixed depth')
            for cycle in self.cycles:cycle.run()
            depth=self.model.full_depth
        logits=self.finish.run()
        return logits,depth,scores
