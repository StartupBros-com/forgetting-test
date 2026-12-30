"""table.py: print the README's results table from results/*.jsonl, with score.py's own counts."""
import glob,re,subprocess,sys,os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
N={'full':'Full memory','bits4':'Every token kept, 4-bit numbers','bits2':'Every token kept, 2-bit numbers','kvzip':'KVzip','expected_attention':'Expected Attention','streaming_llm':'StreamingLLM (first and most recent)','snapkv':'SnapKV','knorm':'Smallest key norm','random':'Random'}
def read(p):
    out=subprocess.run([sys.executable,'-IB','score.py',*sorted(glob.glob(p))],capture_output=True,text=True,check=True).stdout;r={}
    for l in out.splitlines():
        m=re.match(r'(\w+)\s+(\d+)x\s+(\d+)/(\d+)\s+(\d+)%\s+\[[^]]*\]\s+(\d+)%\s+([\d.]+)%',l)
        if m:r[m[1],int(m[2])]=(f'{m[5]}%',f'{float(m[7]):.0f}%',int(m[4]))
    return r
Q,L=read('results/qwen-*.jsonl'),read('results/llama-*.jsonl')
print(f"| What is kept | Memory | Facts kept, Qwen3-4B ({Q['full',1][2]}) | Same next word | Facts kept, Llama-3.1-8B ({L['full',1][2]}) | Same next word |\n|---|---|---|---|---|---|")
for k,x in [('full',1),('bits4',4),('bits2',6),*[(m,4) for m in ('kvzip','expected_attention','streaming_llm','snapkv','knorm','random')]]:
    mem={1:'all',6:'1/6'}.get(x,'1/4');q,l=Q[k,x],L[k,x];print(f'| {N[k]} | {mem} | **{q[0]}** | {q[1]} | **{l[0]}** | {l[1]} |')
print('\nAt other sizes (facts kept, Qwen / Llama):\n\n| | 1/2 | 1/4 | 1/10 |\n|---|---|---|---|')
for m in ('kvzip','expected_attention','streaming_llm','snapkv'):print(f'| {N[m]} | '+' | '.join(f"{Q[m,x][0]} / {L[m,x][0]}" for x in (2,4,10))+' |')
