"""Utilities for the KinDroid branch contribution experiment.
The cache is discarded before exemplar selection. It stores only allowed training
slots, keyed by exact transformed input values, with at most two views per slot.
"""
import hashlib,json,logging,math,os
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from utils.branch_gap import nominations,select_pairs,auxiliary

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def restore_initial(obj,loader,epochs):
    """Load only T0 weights, then recompute legitimate memory and evaluation.
    On these release configs augmentation runs in worker processes, ResNet34
    has no stochastic training layer, and SGD does not consume the torch RNG.
    Match CPU RNG draws by using the same DataLoader shuffle and worker-base seed
    on a range dataset, without replaying training or reading future predictions.
    T1 training before fine-tuning is cross-checked against the archived trace.
    """
    a=obj.args
    d=Path(os.environ['KINDROID_T0'])
    assert obj._cur_task==0 and loader.num_workers>0 and not loader.persistent_workers
    assert loader.generator is None and not loader.drop_last and a['convnet_type']=='resnet34'
    assert sha(d/'student.pt')==a['gap_initial_sha'] and sha(d/'epochs.json')==a['gap_epochs_sha']
    payload=torch.load(d/'student.pt',map_location='cpu',weights_only=True)
    assert payload['task']==0 and payload['seen_classes']==obj._total_classes
    assert payload['fingerprint']==a['gap_initial_fingerprint']
    obj._network.load_state_dict(payload['state_dict'],strict=True)
    obj.train()
    records=json.loads((d/'epochs.json').read_bytes())
    assert len(records)==epochs
    shadow=DataLoader(range(len(loader.dataset)),batch_size=loader.batch_size,shuffle=True,
                      num_workers=0,collate_fn=len)
    for epoch,r in enumerate(records):
        assert r['task']==0 and r['phase']=='initial' and r['epoch']==epoch+1
        assert sum(shadow)==len(loader.dataset)
        r['initial_reference']=a['gap_initial_ref']
        r['reference_seconds']=r['seconds']
        r['seconds']=0.0
        r['gap_mode']=None
        obj._epoch_records.append(r)
    logging.info('INITIAL_REUSED reference=%s training_epochs_in_reference=%s fingerprint=%s',
                 a['gap_initial_ref'],epochs,payload['fingerprint'])

class FrozenCache:
    """A hit requires identical slot, transformed input and full batch size.
    Evaluation, replay construction, partial batches and training of the latest
    branch always use direct forward passes. Periodically audit multi-hit batches.
    """
    def __init__(self,net,loader,enabled):
        self.net=net
        self.n=len(loader.dataset)
        self.b=loader.batch_size
        self.enabled=enabled and self.n>=self.b and self.n<=12000
        self.keys=None
        self.hits=self.misses=self.checks=self.short=0
        self.base_checks=0
        if self.enabled:
            assert len(net.convnets)>1
            assert all(not p.requires_grad for m in net.convnets[:-1] for p in m.parameters())
    def counters(self):return (self.hits,self.misses,self.checks,self.short,self.base_checks)
    @torch.no_grad()
    def old(self,x):
        return torch.cat([m(x)['features'] for m in self.net.convnets[:-1]],1)
    @torch.no_grad()
    def fetch(self,idx,x):
        if self.keys is None:
            self.valid=torch.zeros(2,self.n,device=x.device,dtype=torch.bool)
            self.keys=torch.zeros((2,self.n,*x.shape[1:]),device=x.device,dtype=x.dtype)
            self.vals=torch.empty((2,self.n,self.net.feature_dim-self.net.out_dim),device=x.device,dtype=x.dtype)
        ix=idx.to(x.device,non_blocking=True)
        m0=self.valid[0,ix] & (self.keys[0,ix]==x).flatten(1).all(dim=1)
        m1=self.valid[1,ix] & (self.keys[1,ix]==x).flatten(1).all(dim=1)
        if (m0|m1).all().item():
            v=self.vals[(~m0).long(),ix]
            self.hits+=1
            if self.hits==1 or self.hits%300==0:
                if not torch.equal(v,self.old(x)):
                    raise RuntimeError('Frozen feature cache disagreed with direct forward')
                self.checks+=1
            return v
        # Recompute the whole batch, including all rows already present. A
        # third view is never approximated. Only slots appearing in loader are used.
        v=self.old(x)
        w=(self.valid[0,ix] & ~m0).long()
        self.keys[w,ix]=x
        self.vals[w,ix]=v
        self.valid[w,ix]=True
        self.misses+=1
        return v
    def forward(self,idx,x):
        net=self.net
        if not self.enabled or len(x)!=self.b:
            self.short+=1
            return net(x)
        assert net.training and all(not m.training for m in net.convnets[:-1])
        old=self.fetch(idx,x)
        latest=net.convnets[-1](x)
        z=torch.cat([old,latest['features']],1)
        out=net.fc(z)
        out.update(features=z,IB_features=latest['IB_features'],
                   old_logits=net.oldfc(z[:,:-net.out_dim])['logits'])
        return out
    @torch.no_grad()
    def base_scores(self,base,out,x):
        z=base.fc(out['features'][:,:self.net.out_dim].detach().contiguous())['logits']
        if self.base_checks<2:
            if not torch.equal(z,base(x)['logits']):
                raise RuntimeError('The first feature block does not match the frozen initial teacher')
            self.base_checks+=1
        return z

class Tracker:
    """Training diagnostics only. Never select a model by test results."""
    def __init__(self,obj,phase,epoch):
        self.cache=obj._gap_cache
        self.initial=self.cache.counters() if self.cache else None
        self.mode=obj.args['gap_mode'] if phase=='finetune' else None
        self.strategy=obj.args['gap_strategy'] if self.mode else None
        self.n=self.nbatch=self.active_batches=self.steps=0
        self.grad=None
        self.accum=None
        self.epoch=epoch
        self.selection=obj.args['gap_selection']
        self.pair_seed=None
        self.pair_rng=None
        if self.mode and self.selection=='random':
            self.pair_seed=int(obj.args['seed'])*1000000+int(obj._cur_task)*10000+int(epoch)
            self.pair_rng=torch.Generator(device='cpu').manual_seed(self.pair_seed)

    def add(self,obj,out,y,base,clf):
        net=obj._network
        a=obj.args
        k=out['old_logits'].shape[1]
        new=y>=k
        ix=select_pairs(out['logits'],y,out['old_logits'],base,a['gap_topk'],self.strategy,self.pair_rng)
        loss,s=auxiliary(out['features'],net.fc.weight,net.fc.bias,net.out_dim,y,ix,
                         margin=a['gap_margin'],mode=self.mode)
        self.steps+=1
        self.n+=s['n']
        if s['n'] and self.grad is None:
            # Derivatives at the latest feature tensor do not accumulate parameter gradients.
            dx,=torch.autograd.grad(clf,out['features'],retain_graph=True)
            da,=torch.autograd.grad(loss,out['features'],retain_graph=True)
            self.grad=[float(dx[:,-net.out_dim:].norm()),float(a['gap_eta']*da[:,-net.out_dim:].norm())]
        with torch.no_grad():
            dual=nominations(out['old_logits'][new],base[new],a['gap_topk'],'dual')
            prev=nominations(out['old_logits'][new],None,a['gap_topk'],'previous')
            exclusive=dual & ~prev
            entries=[new.sum(),dual.sum(),exclusive.sum()]
            if s['n']:
                self.nbatch+=1
                mask=s['mask_gap']; gain=s['branch_gain']; total=mask+gain
                enough=mask>=2*a['gap_margin']
                act=s['active']
                a0,a1=ix.unbind(1)
                candidate_id=new.long().cumsum(dim=0)[a1]-1
                entries.extend([act.sum(),enough.sum(),(enough & (gain<0)).sum(),
                                ((~enough)&act).sum(),(gain<0).sum(),mask.sum(),gain.sum(),total.sum(),
                                exclusive[candidate_id,y[a0]].sum(),
                                out['features'][:,-net.out_dim:].norm(dim=1).mean(),
                                act.any(), loss.detach(),(total<2*a['gap_margin']).sum()])
            else:
                entries.extend([loss.detach()]*13)
            line=torch.stack([e.to(torch.float64) for e in entries])
            if self.accum is None:self.accum=line
            else:self.accum+=line
        return clf+a['gap_eta']*loss

    def finish(self,rec,a):
        rec['gap_mode']=self.mode
        rec.update(ablation_arm=a['ablation_arm'],teacher_mode=a['teacher_mode'],lambda_mode=a['lambda_mode'],
                   gap_selection=self.selection if self.mode else None,pair_seed=self.pair_seed)
        rec['finetune_new_weight']=1.0 if self.mode else None
        if self.cache is not None:
            rec['frozen_cache_delta']=[i-j for i,j in zip(self.cache.counters(),self.initial)]
        if self.mode and self.mode!='off':
            n=self.n
            z=self.accum.tolist()
            rec.update(gap_strategy=self.strategy,gap_eta=a['gap_eta'],gap_margin=a['gap_margin'],
                       batches=self.steps,batches_with_pairs=self.nbatch,pairs=n,
                       new_samples=int(z[0]),dual_candidates=int(z[1]),
                       exclusive_initial_candidates=int(z[2]),active_pairs=int(z[3]),
                       mask_already_sufficient=int(z[4]),erosion_pairs=int(z[5]),
                       repair_active=int(z[6]),negative_gain=int(z[7]),
                       mean_mask=z[8]/n if n else None,mean_gain=z[9]/n if n else None,
                       mean_full=z[10]/n if n else None,
                       selected_initial_unique=int(z[11]) if self.strategy=='dual' else None,
                       latest_feature_norm=z[12]/self.nbatch if self.nbatch else None,
                       active_batches=int(z[13]),pair_loss=z[14]/self.steps,
                       plain_active_count=int(z[15]),first_pair_clf_and_aux_grad=self.grad)
            assert 0<=rec['active_pairs']<=n and 0<=rec['active_batches']<=self.nbatch
            if self.mode=='protect':assert rec['active_pairs']==rec['erosion_pairs']+rec['repair_active']
            assert math.isclose(rec['loss'], rec['class_loss']+a['gap_eta']*rec['pair_loss'],rel_tol=1e-5,abs_tol=1e-6)
