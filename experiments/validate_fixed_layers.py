import os
import argparse
ap=argparse.ArgumentParser();ap.add_argument("--model",required=True);ap.add_argument("--fixture",required=True);args=ap.parse_args()
"""All five real predictor layers, same causal teacher activations, BF16 fixed GEMM error."""
import torch,json,time,types,collections
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from vllm_omni.model_executor.models.common.qwen3_code_predictor import CodePredictorBaseModel
from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import Qwen3TTSTalkerCodePredictorConfig
from vllm_omni.model_executor.models.common.lychee_kv_predictor import FixedKV
from vllm_omni.model_executor.models.common.lychee_rms import apply_norm
from vllm_omni.model_executor.models.common.lychee_rope_cache import fused as qkv_cached
from vllm_omni.model_executor.models.common.lychee_gateup import fused as gate_fused
from vllm_omni.model_executor.models.common.lychee_resnorm import addnorm
from vllm_omni.model_executor.models.common.lychee_fixed_gemm import run as fixed_mm
def law(logit,temp,k):
 scaled=logit/temp
 if k:scaled=scaled.masked_fill(scaled<scaled.topk(k,dim=-1).values[...,-1:],-torch.inf)
 return scaled.float().softmax(-1)
assert torch.cuda.is_available();torch.set_num_threads(2);torch.manual_seed(227);start=time.monotonic()
f=torch.load(args.fixture,weights_only=True,map_location='cpu');H,E=f['h'].cuda(),f['e'].cuda();cfg=json.load(open(os.path.join(args.model,'config.json')))['talker_config']['code_predictor_config'];m=CodePredictorBaseModel(Qwen3TTSTalkerCodePredictorConfig(**cfg),embedding_dim=2048).eval().bfloat16();proj=nn.Linear(2048,1024,bias=True,dtype=torch.bfloat16);heads=nn.ModuleList([nn.Linear(1024,2048,bias=False,dtype=torch.bfloat16) for _ in range(15)])
with safe_open(os.path.join(args.model,'model.safetensors'),framework='pt',device='cpu') as w:
 pre='talker.code_predictor.';prefix=pre+'model.';m.load_state_dict({k[len(prefix):]:w.get_tensor(k) for k in w.keys() if k.startswith(prefix)},strict=True);proj.load_state_dict({k:w.get_tensor(pre+'small_to_mtp_projection.'+k) for k in ('weight','bias')});
 for i,head in enumerate(heads):head.load_state_dict({'weight':w.get_tensor(pre+f'lm_head.{i}.weight')})
p=types.SimpleNamespace(model=m.cuda(),small_to_mtp_projection=proj.cuda(),lm_head=heads.cuda());stats={};gen=torch.Generator(device='cuda').manual_seed(227)
def record(B,i,name,ref,y):
 d=(y.float()-ref.float()).abs();k=(B,i,name);r=stats.setdefault(k,{'shape':[B,ref.shape[-1]],'n':0,'exact':0,'max_abs':0.0,'abs_sum':0.0,'squared_signal':0.0,'squared_error':0.0});r['n']+=d.numel();r['exact']+=int((ref==y).sum());r['max_abs']=max(r['max_abs'],float(d.max()));r['abs_sum']+=float(d.sum());r['squared_signal']+=float(ref.float().square().sum());r['squared_error']+=float(d.square().sum())
with torch.inference_mode():
 fixed=FixedKV(p)
 for B in (16,24,32):
  x=proj(torch.cat((H[:B],E[:B]),dim=1));cache=[None]*5;emb=m.get_input_embeddings();pos=torch.arange(16,device=x.device).reshape(1,16).expand(B,-1)
  for k in range(15):
   off=0 if k==0 else k+1;L=x.shape[1];cs,sn=(t[:,off:off+L].expand(B,-1,-1) for t in fixed.rope_table);h=apply_norm(m.layers[0].input_layernorm,x)
   for i,layer in enumerate(m.layers):
    a=layer.self_attn;gp=layer.mlp;ref=F.linear(h,a._lychee_qkv,a._lychee_qkv_b)
    if L==1:
     assert a._lychee_qkv_b is None and hasattr(a,'_lychee_qkv_t');v=fixed_mm(h.reshape(B,-1).contiguous(),a._lychee_qkv_t,(32,64,64,4,3) if B<=24 else (32,64,32,4,4)).reshape_as(ref);record(B,i,'QKV',ref,v)
    if cache[i] is None:
     ck=torch.empty((B,8,16,128),device=x.device,dtype=x.dtype);cv=torch.empty_like(ck);cache[i]=(ck,cv)
    ck,cv=cache[i];q,kk,vv=qkv_cached(ref,a.q_norm.weight,a.k_norm.weight,cs,sn,ck,cv,off,a.q_norm.variance_epsilon,a.k_norm.variance_epsilon);att=F.scaled_dot_product_attention(q,kk,vv,is_causal=L>1,enable_gqa=a.is_gqa,scale=a.scaling);x,h=addnorm(x,a.o_proj(att.transpose(1,2).reshape(B,L,-1)),layer.post_attention_layernorm)
    ref=F.linear(h,gp._lychee_gateup)
    if L==1:
     vv=fixed_mm(h.reshape(B,-1).contiguous(),gp._lychee_gateup_t,(32,32,64,4,3)).reshape_as(ref);record(B,i,'GateUp',ref,vv)
    down=gp.down_proj(gate_fused(ref));nxt=m.layers[i+1].input_layernorm if i+1<len(m.layers) else m.norm;x,h=addnorm(x,down,nxt)
   prob=law(heads[k](h[:,-1,:]),.9,50);code=torch.multinomial(prob,1,generator=gen)
   if k<14:x=proj(emb[k](code))
  print('VALIDATED',B,'real14-code steps all five layers',round(time.monotonic()-start,2),flush=True)
for k,r in stats.items():r['bit_exact_fraction']=r['exact']/r['n'];r['mean_abs']=r['abs_sum']/r['n'];r['rmse']=(r['squared_error']/r['n'])**.5
out=[{'batch':B,'layer':i,'op':op,**r} for (B,i,op),r in stats.items()];json.dump(out,open('fixed-layer-validation.json','w'),indent=2)
print('DONE',len(out),'cases','global_bit_exact',sum(r['exact'] for r in out)/sum(r['n'] for r in out),'max_abs',max(r['max_abs'] for r in out),flush=True)
