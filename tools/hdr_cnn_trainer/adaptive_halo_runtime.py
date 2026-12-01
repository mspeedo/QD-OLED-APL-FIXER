"""Exact frozen X36 Fast9 residual and adaptive mask runtime in Torch FP32."""
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from train_hdr_cnn import extract_d4_features_2d

WEIGHTS=json.loads(Path(__file__).with_name("adaptive_halo_frozen_fast9.json").read_text())

def smoothstep(a,b,x):
    t=((x-a)/(b-a)).clamp(0,1)
    return t*t*(3-2*t)

class FrozenFast9(nn.Module):
    def __init__(self):
        super().__init__()
        for k in ("w1","b1","a1","w2","b2","a2","w3","b3"):
            self.register_buffer(k,torch.tensor(WEIGHTS[k],dtype=torch.float32))
    def forward(self,f):
        # Same layer order and PReLU slopes, including negative slopes.
        h=F.conv2d(f,self.w1.T[:,:,None,None],self.b1)
        h=torch.where(h>=0,h,h*self.a1[None,:,None,None])
        h=F.conv2d(h,self.w2.T[:,:,None,None],self.b2)
        h=torch.where(h>=0,h,h*self.a2[None,:,None,None])
        return F.conv2d(h,self.w3[None,:,None,None],self.b3.reshape(1))

class AdaptiveMask(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=nn.Conv2d(5,2,1)
        self.fc2=nn.Conv2d(2,1,1)
        # Non-degenerate start: both hidden units active on most features,
        # output inside saturation interval. 15 trainable parameters.
        nn.init.uniform_(self.fc1.weight,-.25,.25)
        nn.init.constant_(self.fc1.bias,.4)
        nn.init.uniform_(self.fc2.weight,-.15,.15)
        nn.init.constant_(self.fc2.bias,.5)
    def forward(self,features):
        return self.fc2(F.relu(self.fc1(features))).clamp(0,1)

@torch.no_grad()
def prepare(frozen,x,intensity):
    f,p,hi,lo=extract_d4_features_2d(x)
    r=hi-lo
    cross_range=f[:,3:4]-f[:,4:5]
    spike=torch.maximum(-f[:,3:4],f[:,4:5]).clamp_min(0)
    flat=((r-.0005)/.002).clamp(0,1)
    alias=((cross_range-.18)*5).clamp(0,1)
    firefly=((spike-.075)*8).clamp(0,1)
    d=frozen(f).clamp(-.5,.5)*.22*flat*(1-(alias+firefly).clamp(0,1))*intensity
    bounded=torch.maximum(torch.minimum(d,hi-p),lo-p)
    p0,p1,p2=(x[:,:-2,:-2],x[:,:-2,1:-1],x[:,:-2,2:])
    p3,p4,p5=(x[:,1:-1,:-2],x[:,1:-1,1:-1],x[:,1:-1,2:])
    p6,p7,p8=(x[:,2:,:-2],x[:,2:,1:-1],x[:,2:,2:])
    a=torch.stack((p4-p0,p5-p1,p7-p3,p8-p4),1)
    b=torch.stack((p1-p3,p2-p4,p4-p6,p5-p7),1)
    aa=(a*a).sum(1,keepdim=True); bb=(b*b).sum(1,keepdim=True)
    ab2=2*(a*b).sum(1,keepdim=True)
    coh=(( (aa-bb).square()+ab2.square())/(aa+bb).square().clamp_min(2.5e-13)).clamp(0,1)
    agr=(torch.maximum(a.sum(1,keepdim=True).abs(),b.sum(1,keepdim=True).abs())/
         torch.maximum(a.abs(),b.abs()).sum(1,keepdim=True).clamp_min(5e-7)).clamp(0,1)
    gate=smoothstep(.008,.016,r)*smoothstep(.45,.65,hi)
    baseline=smoothstep(.45,.85,coh)*smoothstep(.65,.90,agr)*gate
    # Full deterministic protection on unmistakably coherent/monotone
    # edges; smooth ramp avoids a new hard spatial discontinuity.
    floor=smoothstep(.85,.95,coh)*smoothstep(.90,.98,agr)
    risk=((d-bounded).abs()/d.abs().clamp_min(1e-7)).clamp(0,1)
    features=torch.cat((coh,agr,(r*8).clamp(0,1),hi,risk),1)
    return dict(features=features,p=p,d=d,bounded=bounded,gate=gate,
                baseline=baseline,floor=floor,coh=coh,agr=agr,hi=hi,r=r)

def mask_for(model,q):
    return torch.maximum(model(q["features"]),q["floor"])*q["gate"]

def output(q,m):
    delta=(q["d"]+m*(q["bounded"]-q["d"]))*(1-m)
    # Neutral HDR10 PQ output; identical black guard for the grayscale data.
    guard=torch.where(delta>0,(q["p"]*32).clamp(0,1),torch.ones_like(delta))
    return (q["p"]+delta*guard).clamp(0,1)

def export_hlsl(model):
    w=model.fc1.weight.detach().cpu().numpy()[:,:,0,0]
    b=model.fc1.bias.detach().cpu().numpy()
    v=model.fc2.weight.detach().cpu().numpy().reshape(-1)
    c=float(model.fc2.bias.detach().cpu()[0])
    def f(x): return f"{float(x):.9f}"
    def v2(x): return "float2("+", ".join(f(y) for y in x)+")"
    names=["coherence2","agreement","contrast","peakPQ","risk"]
    lines=["// Adaptive HDR anti-halo directional mask: 5 -> 2 -> 1, 15 parameters.",
           "// Inputs: exact current classifier features; localRange is scaled inside.",
           "float RunAdaptiveAntiHaloMask(float coherence2, float agreement, float localRange, float peakPQ, float risk)",
           "{","    float contrast = saturate(localRange * 8.0);",
           f"    float2 h = {v2(b)};"]
    lines.extend(f"    h += {name} * {v2(w[:,i])};" for i,name in enumerate(names))
    lines += ["    h = max(h, 0.0.xx);",f"    return saturate(dot(h, {v2(v)}) + ({f(c)}));","}"]
    return "\n".join(lines)+"\n"

def export_parity(model,features):
    # Evaluate exported decimal literals with ordered scalar/vector operations.
    w=model.fc1.weight.detach().cpu().numpy()[:,:,0,0]
    b=model.fc1.bias.detach().cpu().numpy()
    v=model.fc2.weight.detach().cpu().numpy().reshape(-1)
    c=float(model.fc2.bias.detach().cpu()[0])
    def rounded(a):
        import numpy as np
        return torch.tensor(np.vectorize(lambda x:float(f"{float(x):.9f}"))(a),device=features.device,dtype=torch.float32)
    w,b,v,c=map(rounded,(w,b,v,c))
    h=b[None,:,None,None].expand(features.shape[0],2,*features.shape[2:]).clone()
    for i in range(5): h=h+features[:,i:i+1]*w[:,i][None,:,None,None]
    pred=(h.relu()*v[None,:,None,None]).sum(1,keepdim=True)+c
    return float((pred.clamp(0,1)-model(features)).abs().max())
