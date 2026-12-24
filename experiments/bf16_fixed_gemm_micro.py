"""True model weight and true authorized prefilling hidden activates, no fake tensors."""
import os,time,statistics,json,torch,argparse
from torch.nn import functional as F
from safetensors import safe_open
from vllm_omni.model_executor.models.common.qwen3_code_predictor import CodePredictorBaseModel
from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import Qwen3TTSTalkerCodePredictorConfig
from vllm_omni.model_executor.models.common.lychee_rms import apply_norm
from bf16_fixed_gemm import run
ap=argparse.ArgumentParser();ap.add_argument("--model",required=True,help="Path to Qwen3-TTS-12Hz-1.7B-Base");ap.add_argument("--fixture",required=True,help="Authorized real talker hidden/layer0 embedding .pt, keys h and e, BF16 [32,1,2048]");ap.add_argument("--output",default="bf16-fixed-gemm-micro.json");args=ap.parse_args()
assert torch.cuda.is_available();torch.set_num_threads(2);start=time.monotonic();torch.manual_seed(227)
def bench(fn):
 for _ in range(8):fn()
 g=torch.cuda.CUDAGraph();stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
 with torch.cuda.graph(g,stream=stream):
  for _ in range(80):fn()
 torch.cuda.current_stream().wait_stream(stream);g.replay();torch.cuda.synchronize();vals=[]
 for i in range(5):
  a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record();g.replay();b.record();b.synchronize();vals.append(a.elapsed_time(b)/80*1000)
 return statistics.median(vals)
def diff(y,z):
 d=(y.float()-z.float()).abs();return {'bit_exact_fraction':float((y==z).float().mean()),'max_abs':float(d.max()),'mean_abs':float(d.mean()),'cosine':float(F.cosine_similarity(y.float().flatten(),z.float().flatten(),dim=0))}
@torch.inference_mode()
def main():
 f=torch.load(args.fixture,weights_only=True,map_location='cpu');h,e=f['h'].cuda(),f['e'].cuda()
 cfg=json.load(open(os.path.join(args.model,'config.json')))['talker_config']['code_predictor_config'];m=CodePredictorBaseModel(Qwen3TTSTalkerCodePredictorConfig(**cfg),embedding_dim=2048).eval().bfloat16()
 with safe_open(os.path.join(args.model,'model.safetensors'),framework='pt',device='cpu') as w:
  pre='talker.code_predictor.';prefix=pre+'model.';sd={k[len(prefix):]:w.get_tensor(k) for k in w.keys() if k.startswith(prefix)};m.load_state_dict(sd,strict=True);p=w.get_tensor(pre+'small_to_mtp_projection.weight').cuda();bias=w.get_tensor(pre+'small_to_mtp_projection.bias').cuda()
 m=m.cuda();layer=m.layers[0];x=F.linear(torch.cat((h,e),dim=1),p,bias);n=apply_norm(layer.input_layernorm,x);pos=torch.arange(2,device=x.device).reshape(1,2).expand(x.shape[0],-1);g=apply_norm(layer.post_attention_layernorm,x+layer.self_attn(n,m.rotary_emb(x,pos)))
 a=n[:,-1,:].contiguous();b=g[:,-1,:].contiguous();gate=layer.mlp.gate_proj.weight;up=layer.mlp.up_proj.weight;down=layer.mlp.down_proj.weight
 c=(F.silu(F.linear(b,gate))*F.linear(b,up)).contiguous();qkv=torch.cat([layer.self_attn.q_proj.weight,layer.self_attn.k_proj.weight,layer.self_attn.v_proj.weight]);gateup=torch.cat([gate,up])
 configs=[(32,32,64,4,3),(32,64,64,4,3),(32,64,32,4,4),(32,128,64,4,3),(32,32,32,4,4)];results=[]
 for name,inp,w in [('QKV',a,qkv),('GateUp',b,gateup),('Down',c,down)]:
  wt=w.t().contiguous()
  for B in (24,32):
   if time.monotonic()-start>145:break
   x=inp[:B].contiguous();old=torch.backends.cuda.preferred_blas_library();base={};ref=None
   for lib in ('cublas','cublaslt'):
    torch.backends.cuda.preferred_blas_library(lib);fn=lambda:F.linear(x,w);z=fn()
    if ref is None:ref=z.clone()
    base[lib]={'us':bench(fn),**diff(z,ref)}
   torch.backends.cuda.preferred_blas_library(old);r={'shape':[B,x.shape[1],w.shape[0]],'name':name,'baselines':base,'triton':[]}
   for cfg in configs:
    if time.monotonic()-start>145:break
    fn=lambda:run(x,wt,cfg)
    try:y=fn();v={'config':cfg,'us':bench(fn),**diff(y,ref)}
    except Exception as err:v={'config':cfg,'error':type(err).__name__}
    r['triton'].append(v)
   results.append(r);print('GEMM_RESULT',json.dumps(r),flush=True);json.dump(results,open(args.output,'w'),indent=2)
 print('DONE',round(time.monotonic()-start,2),'seconds',flush=True)
main()
