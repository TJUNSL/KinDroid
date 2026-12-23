"""Secondary control throughput optimization. Input slots come strictly from the
current permitted train/replay pool. Cache expires before exemplar construction.
This module fails closed if any audited transformation, label, random state,
or frozen branch output differs. No test input or prediction is read here.
"""
import torch,logging
from torch.utils.data import DataLoader,RandomSampler,Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF
from utils.gap_training import FrozenCache
from utils.data_manager import pil_loader

class TwoInputs(Dataset):
    def __init__(self,ds):
        assert ds.use_path
        steps=ds.trsf.transforms
        assert [type(e) for e in steps]==[transforms.Grayscale,transforms.RandomHorizontalFlip,
            transforms.Resize,transforms.ToTensor,transforms.Normalize]
        assert steps[1].p==.50 and steps[0].num_output_channels==1
        self.ds=ds
        self.gray=steps[0]
        self.after=transforms.Compose(steps[2:])
    def __len__(self):return len(self.ds)
    def __getitem__(self,i):
        a=self.gray(pil_loader(self.ds.images[i]))
        return self.after(a),self.after(TF.hflip(a)),self.ds.labels[i]

def draw(loader):
    # A single-process iterator performs the same base seed draw and uses
    # the original batch sampler. Worker-local generators reproduce the one
    # horizontal-flip draw made for each sample of their round-robin batches.
    assert loader.num_workers>0 and not loader.persistent_workers and not loader.drop_last
    assert type(loader.sampler)==RandomSampler and loader.generator is None
    assert loader.sampler.generator is None and not loader.sampler.replacement
    assert loader.worker_init_fn is None and getattr(loader,'in_order',True)
    n=len(loader.dataset)
    dummy=DataLoader(range(n),batch_sampler=loader.batch_sampler,collate_fn=list,num_workers=0)
    it=iter(dummy)
    streams=[torch.Generator().manual_seed(it._base_seed+i) for i in range(loader.num_workers)]
    result=[]
    for step,slots in enumerate(it):
        flags=torch.rand(len(slots),generator=streams[step%len(streams)])<0.5
        result.append(torch.tensor(slots,dtype=torch.long)+n*flags.long())
    assert len(result)==len(loader)
    return result

def views(loader,device,workers):
    helper=DataLoader(TwoInputs(loader.dataset),batch_size=32,shuffle=False,num_workers=workers,
                      generator=torch.Generator().manual_seed(10),pin_memory=device.type=='cuda')
    n=len(loader.dataset)
    bank=None
    labels=torch.empty(n,device=device,dtype=torch.long)
    start=0
    for a,b,y in helper:
        if bank is None:bank=torch.empty((2*n,*a.shape[1:]),dtype=a.dtype,device=device)
        k=len(a)
        bank[start:start+k].copy_(a,non_blocking=True)
        bank[n+start:n+start+k].copy_(b,non_blocking=True)
        labels[start:start+k].copy_(y,non_blocking=True)
        start+=k
    assert start==n
    return bank,torch.cat([labels,labels])

def agree(loader,planned,bank,labels,before):
    target_state=torch.get_rng_state().clone()
    torch.set_rng_state(before)
    n=len(loader.dataset)
    count=0
    for z,(slot,x,y) in enumerate(loader):
        row=planned[z]
        assert torch.equal(slot,row%n),('index order',z)
        ix=row.to(bank.device)
        assert torch.equal(x.to(bank.device),bank.index_select(0,ix)),('transformed inputs',z)
        assert torch.equal(y.to(labels.device),labels.index_select(0,ix)),('labels',z)
        count+=len(x)
    assert count==n and torch.equal(torch.get_rng_state(),target_state),('sampler state',count,n)
    return count

class FixedViewCache(FrozenCache):
    def __init__(self,net,loader,enabled):
        super().__init__(net,loader,enabled)
        self.bank=None
        self.verified=0
        # Single-process smoke loaders and short external protocols retain
        # the already validated primary cache path or direct computation.
        self.use_views=self.enabled and loader.num_workers>0
    @torch.no_grad()
    def prepare(self,loader):
        assert all(not m.training for m in self.net.convnets[:-1])
        before=torch.get_rng_state().clone()
        device=next(self.net.parameters()).device
        self.bank,self.labels=views(loader,device,min(loader.num_workers,3))
        # Never precompute features with a synthetic batch layout. Keep all
        # forward passes and the inherited frozen cache in the same order
        # and with exactly the same full/partial batches as the primary.
        assert torch.equal(torch.get_rng_state(),before)
    def batches(self,loader,phase,epoch):
        if not self.use_views:
            yield from loader
            return
        if self.bank is None:self.prepare(loader)
        before=torch.get_rng_state().clone()
        sel=draw(loader)
        if epoch==0 or (epoch+1)==(100 if phase=='incremental' else 80):
            self.verified+=agree(loader,sel,self.bank,self.labels,before)
            logging.info('VIEW_AUDIT task=%d phase=%s epoch=%d n=%d exact=true',
                          len(self.net.convnets)-1,phase,epoch+1,self.n)
        for key in sel:
            idx=key.to(self.bank.device,non_blocking=True)
            yield idx.remainder(self.n),self.bank.index_select(0,idx),self.labels.index_select(0,idx)
