import argparse,base64,concurrent.futures,hashlib,io,json,math,pathlib,time
import numpy as np,requests,soundfile as sf
P=argparse.ArgumentParser()
for k,d,t in [('port',8091,int),('mode','cached',str),('n',16,int),('c',1,int),('length',50,int),('prefix','benchmark-a',str)]:
 P.add_argument('--'+k,type=t,default=d)
P.add_argument('--references',required=True,help='directory of exactly sixteen authorized .flac reference clips')
P.add_argument('--seed',type=int,default=None)
P.add_argument('--rpm-arrival',type=float,default=0)
a=P.parse_args(); base=f'http://127.0.0.1:{a.port}/v1/audio'; refs=sorted(pathlib.Path(a.references).glob('*.flac'));assert len(refs)==16
phrases=['\u6211\u5230\u4e86\u3002','\u5148\u7b49\u6211\u4e00\u4e0b\u3002','\u73b0\u5728\u53ef\u4ee5\u5f00\u59cb\u4e86\u3002','\u6211\u9a6c\u4e0a\u56de\u6765\u3002','\u597d\u7684\uff0c\u6ca1\u6709\u95ee\u9898\u3002','\u4e0d\u7528\u7740\u6025\u3002','\u8fd9\u8fb9\u6709\u4eba\u3002','\u6211\u4eec\u4e00\u8d77\u8d70\u5427\u3002']
long='\u4eca\u5929\u6211\u4eec\u4e00\u8d77\u53bb\u770b\u770b\u9644\u8fd1\u7684\u98ce\u666f\uff0c\u5148\u6cbf\u7740\u5c0f\u8def\u8d70\u4e00\u5c0f\u6bb5\uff0c\u7b49\u5927\u5bb6\u51c6\u5907\u597d\u4e86\u5c31\u51fa\u53d1\uff0c\u8bb0\u5f97\u5e26\u4e0a\u6c34\u548c\u5916\u5957\uff0c\u5230\u4e86\u4e4b\u540e\u518d\u4f11\u606f\u4e00\u4e0b\u3002'
mixed=['等我一下。','先别开门我还没到。','大家都准备好了我们再出发。','我在楼下。','前面有车我们绕路。','这边声音太大你能再说一遍。']
assert [sum('\u4e00'<=k<='\u9fff' for k in x) for x in mixed]==[4,8,12,4,8,12]
def wav(path):
 x,s=sf.read(path,dtype='int16'); f=io.BytesIO();sf.write(f,x,s,format='WAV',subtype='PCM_16');return f.getvalue()
rawrefs=[wav(r) for r in refs]
def run(i,deadline=None):
 idx=i%len(refs); voice=a.prefix+'-'+str(idx); text=long if a.length==50 else (mixed[i%len(mixed)] if a.length==0 else phrases[i%len(phrases)])
 t=time.perf_counter() if deadline is None else deadline; up=0
 if a.mode=='fresh':
  voice=a.prefix+'-fresh-'+str(i)
  u=requests.post(base+'/voices',files={'audio_sample':('voice.wav',rawrefs[idx],'audio/wav')},data={'name':voice,'consent':'explicitly-authorized-test-reference'},timeout=30)
  if not u.ok: raise ValueError('upload '+str(u.status_code)+' '+u.text[:300])
  up=time.perf_counter()-t
 elif a.mode=='cached':voice=a.prefix+'-fresh-'+str(idx)
 elif a.mode=='faster':voice=refs[idx].stem
 d={'input':text,'voice':voice,'response_format':'pcm'}
 if a.mode!='faster':d.update(task_type='Base',language='Chinese',stream=True,stream_format='audio',x_vector_only_mode=True)
 else:d['model']='tts-1'
 if a.seed is not None and a.mode!='faster':d['seed']=a.seed
 first=audible=None; cc=0; raw=bytearray(); maxgap=0; prev=None
 with requests.post(base+'/speech',json=d,stream=True,timeout=(10,120)) as r:
  if not r.ok:raise ValueError(str(r.status_code)+' '+r.text[:600])
  if 'json' in r.headers.get('Content-Type','') or 'event-stream' in r.headers.get('Content-Type',''):raise ValueError(r.headers['Content-Type'])
  for c in r.iter_content(chunk_size=None):
   if not c:continue
   now=time.perf_counter()
   if first is None:first=now
   if prev is not None:maxgap=max(maxgap,now-prev)
   prev=now;cc+=1;raw.extend(c)
   if audible is None and len(c)//2 and np.abs(np.frombuffer(c[:len(c)//2*2],dtype='<i2').astype(np.int32)).max()>400:audible=now
 end=time.perf_counter()
 if first is None or audible is None or len(raw)%2 or len(raw)<4800:raise ValueError('invalid PCM '+str(len(raw)))
 if i<16:
  import wave
  out=pathlib.Path('qa-audio');out.mkdir(exist_ok=True)
  with wave.open(str(out/(a.prefix+'-'+a.mode+'-c'+str(a.c)+'-i'+str(i)+'-'+str(a.length)+'.wav')),'wb') as wf:
   wf.setparams((1,2,24000,0,'NONE','not compressed'));wf.writeframes(raw)
 z={'i':i,'voice':voice,'up_ms':round(up*1e3,1),'first_ms':round((first-t)*1e3,1),'audible_ms':round((audible-t)*1e3,1),'total_ms':round((end-t)*1e3,1),'gap_ms':round(maxgap*1e3,1),'chunks':cc,'audio_s':round(len(raw)/48000,3),'pcm_hash':hashlib.sha256(raw).hexdigest()[:12]}
 print('ROW',json.dumps(z),flush=True);return z
t=time.perf_counter();rows=[];errors=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=a.c) as ex:
 def scheduled(i):
  deadline=t+i*60/a.rpm_arrival if a.rpm_arrival>0 else None
  if deadline is not None:
   pause=deadline-time.perf_counter()
   if pause>0:time.sleep(pause)
  return run(i,deadline)
 for f in concurrent.futures.as_completed([ex.submit(scheduled,i) for i in range(a.n)]):
  try:rows.append(f.result())
  except Exception as e:errors.append(str(e));print('ERROR',str(e),flush=True)
wall=time.perf_counter()-t
def pct(k):
 vals=sorted(z[k] for z in rows);return {str(p):vals[math.ceil(p/100*len(vals))-1] for p in (50,95,99)} if vals else {}
print('SUMMARY',json.dumps(dict(vars(a),ok=len(rows),err=len(errors),wall=round(wall,2),rpm=round(60*len(rows)/wall,2),audio_s_per_s=round(sum(r['audio_s'] for r in rows)/wall,2),**{k:pct(k) for k in ['up_ms','first_ms','audible_ms','total_ms','gap_ms']})),flush=True)
