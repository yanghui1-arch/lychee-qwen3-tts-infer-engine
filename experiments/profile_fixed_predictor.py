import argparse
ap=argparse.ArgumentParser();ap.add_argument("--model",required=True);ap.add_argument("--fixture",required=True);args=ap.parse_args()
"""Isolated real-weight residual predictor GPU kernel diagnostic (not service RPM)."""
import os,time,statistics,json,types,torch,hashlib
from torch import nn
from safetensors import safe_open
from vllm_omni.model_executor.models.common.qwen3_code_predictor import CodePredictorBaseModel
from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import Qwen3TTSTalkerCodePredictorConfig
from vllm_omni.model_executor.models.common.lychee_kv_predictor import FixedKV
assert torch.cuda.is_available();torch.set_num_threads(2);torch.manual_seed(227)
mode=os.environ.get('FIXED_MODE','base');print('ENGINE',mode,'BLAS',torch.backends.cuda.preferred_blas_library(),flush=True)
f=torch.load(args.fixture,weights_only=True,map_location='cpu');h,e=f['h'].cuda(),f['e'].cuda();assert h.shape==e.shape==(32,1,2048)
cfg=json.load(open(os.path.join(args.model,'config.json')))['talker_config']['code_predictor_config'];m=CodePredictorBaseModel(Qwen3TTSTalkerCodePredictorConfig(**cfg),embedding_dim=2048).eval().bfloat16()
project=nn.Linear(2048,1024,bias=True,dtype=torch.bfloat16).eval();heads=nn.ModuleList([nn.Linear(1024,2048,bias=False,dtype=torch.bfloat16).eval() for _ in range(15)])
with safe_open(os.path.join(args.model,'model.safetensors'),framework='pt',device='cpu') as w:
 pre='talker.code_predictor.';prefix=pre+'model.';sd={k[len(prefix):]:w.get_tensor(k) for k in w.keys() if k.startswith(prefix)};r=m.load_state_dict(sd,strict=True);assert not r.missing_keys and not r.unexpected_keys
 project.load_state_dict({k:w.get_tensor(pre+'small_to_mtp_projection.'+k) for k in ('weight','bias')})
 for i,head in enumerate(heads):head.load_state_dict({'weight':w.get_tensor(pre+f'lm_head.{i}.weight')})
p=types.SimpleNamespace(model=m.cuda(),small_to_mtp_projection=project.cuda(),lm_head=heads.cuda())
with torch.inference_mode():
 fixed=FixedKV(p);assert p.model.norm.weight.dtype==torch.bfloat16
 def run(B):return fixed(torch.zeros((B,1),dtype=torch.long,device='cuda'),e[:B],h[:B],True,.9,50,None,None)
 codes=[]
 for B in (4,16,24,32):
  for _ in range(4):z=run(B)
  torch.cuda.synchronize();rows=[]
  for _ in range(20):
   a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record();z=run(B);b.record();b.synchronize();rows.append(a.elapsed_time(b));codes.append(z.detach().cpu().clone())
  print('REAL_PREDICTOR',B,'p50_ms',round(statistics.median(rows),3),'p95_ms',round(sorted(rows)[18],3),'alloc_MiB',torch.cuda.memory_allocated()//1048576,'reserved_MiB',torch.cuda.memory_reserved()//1048576,'output_shape',list(z.shape),flush=True)
 if os.environ.get('CAPTURE_NSYS')=='1':
  torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart();torch.cuda.nvtx.range_push('fixed_B24_true_predictor')
  for _ in range(10):z=run(24)
  torch.cuda.synchronize();torch.cuda.nvtx.range_pop();torch.cuda.cudart().cudaProfilerStop()
 torch.save(codes,'fixed-predictor-'+mode+'-codes.pt');print('DONE',flush=True)
