"""Only padded replay slots are eligible for online augmentation.
No test data, model scores or future classes enter the allocation rule.
"""
from collections import Counter, defaultdict
import hashlib
import torch
from utils.view_cache import FixedViewCache, draw, agree


def group_padding(paths, meta, quota):
    """Append the least represented group. Preserve every original exactly once."""
    if len(paths)>=quota:
        return []
    assert len(paths)>0 and len(set(map(str,paths)))==len(paths)
    groups=defaultdict(list)
    for j,path in enumerate(paths):
        row=meta[str(path)]
        assert row['split']=='train' and row['group_id']
        groups[row['group_id']].append(j)
    counts={g:len(v) for g,v in groups.items()}
    result=[]
    for _ in range(quota-len(paths)):
        g=min(groups,key=counts.get)
        result.append(groups[g][counts[g]%len(groups[g])])
        counts[g]+=1
    return result


def padding_mask(dataset, manager, known, budget):
    """Authoritative marker is a repeated training path, never merely a shared group."""
    seen=set()
    duplicates=[]
    per=Counter()
    suff=Counter()
    group=defaultdict(Counter)
    for idx,(path,klass) in enumerate(zip(dataset.images,dataset.labels)):
        k=int(klass)
        info=manager.sample_metadata[str(path)]
        assert info['split']=='train' and info['group_id']
        old=k<known
        if old:
            per[k]+=1
            group[k][info['group_id']]+=1
        if str(path) in seen:
            assert old,('new record repeated',idx,k)
            duplicates.append(idx)
            suff[k]+=1
        else:
            assert not suff[k],('original after padded suffix',idx,k)
        seen.add(str(path))
    assert set(per)==set(range(known)) and all(n==budget//known for n in per.values())
    audit=dict(padded_slots=len(duplicates),padded_classes=len(suff),padded_by_label=dict(suff),
               max_group_by_label={k:max(group[k].values())for k in suff},
               replay_slots=sum(per.values()),pool_slots=len(dataset),
               pad_index_hash=hashlib.sha256(','.join(map(str,duplicates)).encode()).hexdigest())
    return duplicates,audit


def noise_draw(x,mean,std,sigma,seed):
    """Input is normalized 8-bit grayscale. Use a private RNG and clip in image space."""
    rng=torch.Generator(device=x.device).manual_seed(seed)
    raw=(x*std+mean).mul_(255.).round_().clamp_(0.,255.)
    noise=torch.randn(x.shape,device=x.device,dtype=x.dtype,generator=rng)
    y=(raw+noise*sigma).clamp_(0.,255.)
    rms=(y-raw).square().mean().sqrt()
    changed=(y!=raw).flatten(1).any(dim=1).sum()
    return y.div_(255.).sub_(mean).div_(std),rms,changed


class ReplayViews(FixedViewCache):
    """One new draw per extra slot per epoch. Keep original sampler and flip stream.
    Pad-only frozen features are evaluated afresh in full batches with frozen BN.
    All partial batches bypass the cache. Every hit is keyed by the actual float input.
    """
    def __init__(self,obj,loader):
        super().__init__(obj._network,loader,obj.args['gap_cache'])
        self.task=int(obj._cur_task)
        self.seed=int(obj.args['seed'])
        self.sigma=float(obj.args['noise_gray'])
        assert self.sigma in (0.,2.) and self.task>0
        assert obj.args['oversample'] in ('source_last','group_balanced')
        self.duplicates,self.details=padding_mask(loader.dataset,obj.data_manager,obj._known_classes,obj._memory_size)
        self.active=bool(self.duplicates and self.sigma>0)
        if self.active:
            assert self.use_views and self.enabled
            norm=loader.dataset.trsf.transforms[-1]
            self.mean,self.std=float(norm.mean[0]),float(norm.std[0])
            assert self.std>0
        self.replay_check=0
        self.last={}

    @torch.no_grad()
    def prepare(self,loader):
        super().prepare(loader)
        if self.active:
            m=len(self.duplicates)
            self.pad=torch.tensor(self.duplicates,device=self.bank.device,dtype=torch.long)
            self.bank=torch.cat([self.bank,self.bank.new_empty((m,*self.bank.shape[1:]))])
            self.map=torch.arange(2*self.n,device=self.bank.device)
            self.map[self.pad]=self.map[self.pad+self.n]=torch.arange(2*self.n,2*self.n+m,device=self.bank.device)
            assert self.labels[self.pad].max().item()<self.net.oldfc.weight.shape[0]

    @torch.no_grad()
    def prepare_epoch(self,selection,phase,epoch):
        # Each epoch visits each slot precisely once. Give both active conditions
        # the same random numbers for corresponding padded positions.
        n=self.n
        full=torch.cat(selection).to(self.bank.device)
        inverse=full.new_empty(n)
        inverse[full.remainder(n)]=full
        ix=inverse[self.pad]
        x=self.bank.index_select(0,ix)
        salt=1000000*self.seed+10000*self.task+(0 if phase=='incremental' else 5000)+epoch
        y,rms,count=noise_draw(x,self.mean,self.std,self.sigma,salt)
        self.bank[2*n:].copy_(y)
        self.last.update(noise_seed=salt,noisy_slots=int(count.item()),noise_rms_gray=float(rms.item()))
        assert self.last['noisy_slots']==len(self.duplicates)
        if epoch==0:
            assert torch.equal(ix.remainder(n),self.pad)
            assert torch.allclose(((x*self.std+self.mean)*255.).round_().div_(255.).sub_(self.mean).div_(self.std),x,rtol=0,atol=2e-6)
        # First epoch uses direct full-batch misses. For later epochs recompute
        # every augmented row, using the same batch shape as an ordinary hit.
        # Partial batches are always evaluated directly by the inherited forward().
        if self.keys is not None:
            for start in range(0,len(self.pad),self.b):
                rows=self.pad[start:start+self.b]
                v=y[start:start+self.b]
                if len(v)<self.b:
                    v=torch.cat([v,v[:1].expand(self.b-len(v),-1,-1,-1)])
                self.vals[0,rows]=self.old(v)[:len(rows)]
            self.keys[0,self.pad]=y
            self.valid[0,self.pad]=True
            self.valid[1,self.pad]=False
        return full

    @torch.no_grad()
    def fetch(self,idx,x):
        hits=self.hits
        z=super().fetch(idx,x)
        if self.active and self.hits!=hits and (self.replay_check==0 or self.hits%400==1):
            if (self.map[idx]>=2*self.n).any().item():
                assert torch.equal(z,self.old(x)), 'Frozen features differ on online replay inputs'
                self.replay_check+=1
        return z

    def batches(self,loader,phase,epoch):
        self.last=dict(self.details,noise_seed=None,noisy_slots=0,noise_rms_gray=0.,noise_gray=self.sigma)
        if not self.active:
            yield from super().batches(loader,phase,epoch)
            return
        if self.bank is None:self.prepare(loader)
        before=torch.get_rng_state().clone()
        sel=draw(loader)
        last=100 if phase=='incremental' else 80
        if epoch==0 or epoch+1==last:
            self.verified+=agree(loader,sel,self.bank,self.labels,before)
        full=self.prepare_epoch(sel,phase,epoch)
        passed=0
        for idx in full.split(self.b):
            key=self.map.index_select(0,idx)
            passed+=len(idx)
            yield idx.remainder(self.n),self.bank.index_select(0,key),self.labels.index_select(0,idx)
        assert passed==self.n
        self.last['noisy_forward_checks']=self.replay_check
