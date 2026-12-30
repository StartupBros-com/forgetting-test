"""pages.py [REPORTS...] > pages.jsonl : the same pages and questions as plain text, for a method that does not run in kvpress.
One line per report and version (A is the report, B has every fact changed): report, version, page, questions {id: question}. All 12 reports by default."""
import json,os,sys
W=os.path.dirname(os.path.abspath(__file__))
def build(rep):
    """The page as written, the page with every fact changed, the text that follows it, and the facts asked about."""
    D=json.load(open(f'{W}/facts/{rep}.json'));T=D['text']
    P=T.split('\n\n');tail=[]
    while len(' '.join(tail).split())<350:tail.insert(0,P.pop())     # what follows the page, for the next-word score
    ctx='\n\n'.join(P);cont='\n\n'+'\n\n'.join(tail);F=[f for f in D['facts'] if ctx.count(f['sentence'])==1]
    B=ctx
    for f in F:B=B.replace(f['sentence'],f['sentence'].replace(f['old'],f['new']))
    assert all(f['sentence'].replace(f['old'],f['new']) in B for f in F)
    return ctx,B,cont,F
def ask(f):return '\n\nUsing only the text above, answer in as few words as possible. '+f['question']
if __name__=='__main__':
    for rep in sys.argv[1:] or sorted(x[:-5] for x in os.listdir(W+'/facts')):
        A,B,_,F=build(rep)
        for v,page in(('A',A),('B',B)):print(json.dumps(dict(report=rep,version=v,page=page,questions={f['id']:ask(f) for f in F})))
