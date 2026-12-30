"""swap.py REPORT MODEL : does a compressed memory still answer with what the page says?
Each fact is asked twice, once of the original page and once of a page with that fact changed. Memory is compressed before any question is seen.
Also records how often the compressed memory picks the same next word as the full one on the text that follows, the score that usually looks fine."""
import sys,json,os,time,torch
from transformers import pipeline,DynamicCache,AutoTokenizer
import kvpress as K
rep,model=sys.argv[1:3];OUT=os.environ.get('OUT','out');os.makedirs(OUT,exist_ok=True)
D=json.load(open(f'facts/{rep}.json'));T=D['text']
P=T.split('\n\n');tail=[]
while len(' '.join(tail).split())<350:tail.insert(0,P.pop())     # what follows the page, for the next-word score
ctx='\n\n'.join(P);cont='\n\n'+'\n\n'.join(tail);F=[f for f in D['facts'] if ctx.count(f['sentence'])==1]
B=ctx
for f in F:B=B.replace(f['sentence'],f['sentence'].replace(f['old'],f['new']))
assert all(f['sentence'].replace(f['old'],f['new']) in B for f in F)
R=[float(x) for x in os.environ.get('RATIOS','.5,.75,.9,.95').split(',')]
from dataclasses import dataclass
@dataclass
class Bits(K.BasePress):
    """Stored in a few bits, nothing dropped: KIVI's layout (arXiv 2402.02750), keys rounded per channel over groups of 64 tokens and values
    per token over their channels, each group with its own zero and scale in half precision. The last partial group stays exact, as there.
    Rounded once and kept as numbers: the answers are those of a packed cache, the speed is not measured."""
    nbits:int=2;group:int=64
    def post_init_from_model(self,model):pass
    def rnd(self,x,dim):
        x=x.float();lo=x.amin(dim,keepdim=True).half().float();sc=((x.amax(dim,keepdim=True)-lo)/(2**self.nbits-1)).clamp_min(1e-6).half().float()
        return lo+((x-lo)/sc).round().clamp(0,2**self.nbits-1)*sc
    def compress(self,module,hidden_states,keys,values,attentions,kwargs):
        b,h,n,d=keys.shape;m=n//self.group*self.group;k=keys.clone();v=values.clone()
        k[:,:,:m]=self.rnd(keys[:,:,:m].reshape(b,h,-1,self.group,d),3).reshape(b,h,m,d).to(k.dtype)
        v[:,:,:m]=self.rnd(values[:,:,:m].reshape(b,h,m,-1,min(64,d)),4).reshape(b,h,m,d).to(v.dtype)
        return k,v
METHODS={'random':lambda r:K.RandomPress(r,seed=0) if 'seed' in K.RandomPress.__dataclass_fields__ else K.RandomPress(r),
 'streaming_llm':lambda r:K.StreamingLLMPress(r),'snapkv':lambda r:K.SnapKVPress(r),'knorm':lambda r:K.KnormPress(r),
 'expected_attention':lambda r:K.AdaKVPress(K.ExpectedAttentionPress(epsilon=1e-2)) ,'kvzip':lambda r:K.KVzipPress(r)}
def press(m,r):
    p=METHODS[m](r)
    if m=='expected_attention':p.compression_ratio=r
    return p
arms=[('full',0)]+[('bits4',1-4.5/16),('bits2',1-2.5/16)]+[(m,r) for m in METHODS for r in R if m!='random' or r<.8]
only=os.environ.get('ARMS');arms=[a for a in arms if not only or a[0] in only.split(',')]
pipe=pipeline('kv-press-text-generation',model=model,device_map='cuda:0',dtype=torch.bfloat16,model_kwargs={'attn_implementation':'sdpa'});tok=pipe.tokenizer;M=pipe.model
cids=tok.encode(cont,add_special_tokens=False,return_tensors='pt').cuda()[:,:400]
Qs=['\n\nUsing only the text above, answer in as few words as possible. '+f['question'] for f in F];ref={};t0=time.time();LIMIT=72   # 28 cut off a quarter of the wordier answers before they reached the value
with open(f'{OUT}/rows.jsonl','a') as out:
    for m,r in arms:
        for v,text in(('A',ctx),('B',B)):
            t=time.time()
            try:
                c=DynamicCache()
                with torch.inference_mode():
                    a=pipe(text,questions=Qs,press=None if m=='full' else Bits(nbits=int(m[4:])) if m.startswith('bits') else press(m,r),cache=c,max_new_tokens=LIMIT)['answers']
                    n=len(tok.encode(text,add_special_tokens=False));pre=pipe.preprocess(text,[''],'',10**9)['context_ids'].shape[1]
                    lg=M(input_ids=cids,past_key_values=c,position_ids=torch.arange(pre,pre+cids.shape[1],device='cuda')[None]).logits[0,:-1].float()
                    top=lg.argmax(-1);nll=torch.nn.functional.cross_entropy(lg,cids[0,1:]).item()
                if m=='full':ref[v]=top
                same=(top==ref[v]).float().mean().item() if v in ref else None
                out.write(json.dumps(dict(report=rep,model=model,method=m,ratio=r,version=v,ctx_tokens=n,answers={f['id']:x for f,x in zip(F,a)},cut=[f['id'] for f,x in zip(F,a) if len(tok.encode(x,add_special_tokens=False))>=LIMIT-2],next_same=same,next_n=int(top.numel()),nll=nll,sec=round(time.time()-t,1)))+'\n')
            except Exception as e:
                out.write(json.dumps(dict(report=rep,model=model,method=m,ratio=r,version=v,error=f'{type(e).__name__}: {e}'[:400]))+'\n')
            out.flush();print(round(time.time()-t0),m,r,v,round(time.time()-t,1),flush=True);torch.cuda.empty_cache()
