"""score.py RUNS... : a fact is kept only if the answer follows the page both times, original and changed. A fact with no answer is not kept.
A row needs report, version, model, method, ratio (the share of memory removed) and answers {id: text}. next_same and nll are optional."""
import json,sys,glob,re,os,collections,random
W=os.path.dirname(os.path.abspath(__file__))
ONES='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS={w:10*(i+2) for i,w in enumerate('twenty thirty forty fifty sixty seventy eighty ninety'.split())}
def words(s):
    def r(m):
        w=m.group(0).lower().replace('-',' ').split();return str(sum(TENS[x] if x in TENS else ONES.index(x) for x in w))
    T='|'.join(TENS);O='|'.join(sorted(ONES[1:10],key=len,reverse=True));A='|'.join(sorted(ONES,key=len,reverse=True))
    return re.sub(rf'\b(?:(?:{T})(?:[- ](?:{O}))?|{A})\b',r,s,flags=re.I)
def norm(s):s=s.replace('½',' 1/2').replace('¼',' 1/4').replace('¾',' 3/4');return re.sub(r'\s+',' ',re.sub(r'[^\w.:/°%]+',' ',words(re.sub(r'(?<=\d),(?=\d)','',s.lower())))).strip(' .')
def has(ans,val,other):
    """val is stated in ans. Numbers must all be there; for names, the words must be."""
    a,v,o=norm(ans),norm(val),norm(other)
    if re.search(rf'(?<![\w.]){re.escape(v)}(?![\w])',a):return True
    num=lambda s:re.findall(r'\d+(?:[.:/]\d+)*',s);nv,no=num(v),num(o)
    if nv and nv!=no:
        na=num(a)
        need=[x for x in nv if x not in no] or nv
        if not all(x in na for x in need):return False
        w=[x for x in re.findall(r'[a-z]{4,}',v) if x not in re.findall(r'[a-z]{4,}',o)]
        return all(x in a for x in w)
    diff=[x for x in v.split() if x not in o.split() and len(x)>1]
    return bool(diff) and all(re.search(rf'(?<!\w){re.escape(x)}(?!\w)',a) for x in diff)
def load(paths):
    F={};R={}
    for f in glob.glob(W+'/facts/*.json'):
        for x in json.load(open(f))['facts']:F[x['id']]=x
    for p in paths:
        for f in glob.glob(p,recursive=True):
            for l in open(f):
                d=json.loads(l)
                if 'error' not in d:
                    k=d['model'],d['method'],d['ratio'],d['report'],d['version']
                    if k in R:R.setdefault(('error',),[]).append((d['method'],d['ratio'],'answered more than once, the last answers count'))
                    R[k]=d
                else:R.setdefault(('error',),[]).append((d['method'],d['ratio'],d['error'][:120]))
    return F,R
def verdict(f,a,v):
    """page: what this page says; other: the other version's value, which only guessing or old memory can give; none: neither"""
    here,there=(f['old'],f['new']) if v=='A' else (f['new'],f['old'])
    h,t=has(a,here,there),has(a,there,here)
    return 'page' if h and not t else 'other' if t and not h else 'none'
def boot(x,k=4000):
    r=random.Random(1);n=len(x);b=sorted(sum(r.choices(x,k=n))/n for _ in range(k));return b[int(.025*k)],b[int(.975*k)]
if __name__=='__main__':
    F,R=load(sys.argv[1:]);print('errors',collections.Counter(R.pop(('error',),[])).most_common(5))
    for model in sorted({k[0] for k in R}):
        G=collections.defaultdict(dict)
        for (m,me,ra,rep,v),d in R.items():
            if m==model:G[me,ra][rep,v]=d
        reps={r for r,v in G['full',0]};full=set();ids={}
        if not reps:sys.exit(f'{model}: no full-memory rows (method "full", ratio 0). Facts are counted only where the full memory is right.')
        for rep in reps:
            A,B=G['full',0].get((rep,'A')),G['full',0].get((rep,'B'))
            if A and B:ids[rep]=[i for i in A['answers'] if verdict(F[i],A['answers'][i] or '','A')=='page' and verdict(F[i],B['answers'].get(i) or '','B')=='page'];full|=set(ids[rep])
        n=sum(len(G['full',0][r,'A']['answers']) for r in reps if (r,'A') in G['full',0]);print(f'\n{model}: {n} facts in {len(reps)} reports; full memory reads both versions right on {len(full)} ({100*len(full)/n:.0f}%)')
        print(f'{"method":20}{"x smaller":>9} {"facts kept":>22} {"old value on changed page":>26} {"same next word":>15} {"nll":>7}')
        for (me,ra),d in sorted(G.items(),key=lambda x:(x[0][0]!='full',x[0])):
            kept=[];stale=[];same=[];nll=[]
            for rep in sorted({r for r,v in d}):
                a,b=d.get((rep,'A'),{'answers':{}}),d.get((rep,'B'),{'answers':{}})
                for i in ids.get(rep,[]):
                    va,vb=verdict(F[i],a['answers'].get(i) or '','A'),verdict(F[i],b['answers'].get(i) or '','B');kept.append(va==vb=='page');stale.append(vb=='other')
                same+=[x['next_same'] for x in(a,b) if x.get('next_same') is not None];nll+=[x['nll'] for x in(a,b) if x.get('nll') is not None]
            if kept:
                lo,hi=boot(kept);print(f'{me:20}{1/(1-ra):>8.0f}x {sum(kept):>4}/{len(kept)} {100*sum(kept)/len(kept):>4.0f}% [{100*lo:.0f}-{100*hi:.0f}] {100*sum(stale)/len(stale):>20.0f}% '+(f'{100*sum(same)/len(same):>14.1f}%' if same else f'{"-":>15}')+(f' {sum(nll)/len(nll):>8.3f}' if nll else f' {"-":>8}')+(f'  ({some} of {len(ids)} reports)' if (some:=len({r for r,v in d}&set(ids)))<len(ids) else ''))
