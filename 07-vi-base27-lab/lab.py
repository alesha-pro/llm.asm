"""Base27 experimental character bigram, not a trained LLM."""
import argparse, ctypes as c, json, random, time
from pathlib import Path
A = "abcdefghijklmnopqrstuvwxyz "
I8 = c.c_int8
ROOT = Path(__file__).resolve().parent

def trits(i):
    if not 0 <= i < 27: raise ValueError("symbol")
    return [i//9-1, i//3%3-1, i%3-1]

def ids(s):
    if any(ch not in A for ch in s): raise ValueError("use lowercase CVSS a-z and space only")
    return [A.index(ch) for ch in s]

def train(s):
    a = ids(s)
    if len(a)<2: raise ValueError("at least two symbols")
    m = [[0]*27 for _ in A]
    for i,j in zip(a,a[1:]): m[j][i] = min(127,m[j][i]+1)
    return m

def kernel():
    lib = c.CDLL(str(ROOT/"libvidot.so"))
    f = lib.vi_dot
    f.argtypes = [c.POINTER(I8),c.POINTER(I8),c.c_size_t]
    f.restype = c.c_int32
    def dot(x,t):
        if len(x)!=len(t) or len(x)>16777215 or any(v not in (-1,0,1) for v in t) or any(not -128<=v<=127 for v in x):
            raise ValueError("invalid dot operands")
        return f((I8*len(x))(*x),(I8*len(t))(*t),len(x))
    return dot

def predict(m,i,dot):
    t = [int(k==i) for k in range(27)]
    scores = [dot(row,t) for row in m]
    return max(range(27),key=scores.__getitem__) if max(scores)>0 else None

def test(dot):
    rng=random.Random(42)
    cases=[([],[]),([-128,127],[-1,1])]
    for _ in range(1000):
        n=rng.randrange(1,513)
        cases.append(([rng.randrange(-128,128) for _ in range(n)],[rng.randrange(-1,2) for _ in range(n)]))
    for x,t in cases: assert dot(x,t)==sum(a*b for a,b in zip(x,t))
    for i in range(27):
        a,b,d=trits(i)
        assert 9*a+3*b+d==i-13
    m=train("ab ab ab")
    assert predict(m,0,dot)==1 and predict(m,25,dot) is None
    for bad in ["á","A","?"]:
        try: ids(bad)
        except ValueError: pass
        else: raise AssertionError("accepted unsupported symbol")
    print(json.dumps({"dot_parity":len(cases),"base27":27,"prediction_checks":2,"rejection_checks":3,"status":"PASS"}))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--test",action="store_true")
    p.add_argument("--corpus",type=Path)
    p.add_argument("--prompt",default="toiy ")
    p.add_argument("--steps",type=int,default=40)
    a=p.parse_args()
    dot=kernel()
    if a.test: test(dot); return
    if not 0<=a.steps<=4096: p.error("steps must be 0..4096")
    s=a.corpus.read_text(encoding="utf-8").strip("\n") if a.corpus else "toiy iwy tizb vidf toiy iwy tizb vidf"
    v=ids(s)
    cut=int(len(v)*0.8)
    if cut<2: p.error("corpus too small")
    m=train(s[:cut])
    q=ids(a.prompt)
    if not q: p.error("empty prompt")
    pairs=list(zip(v[cut:],v[cut+1:]))
    hit=sum(predict(m,i,dot)==j for i,j in pairs)
    start=time.perf_counter()
    for _ in range(a.steps):
        j=predict(m,q[-1],dot)
        if j is None: break
        q.append(j)
    print(json.dumps({"generated":"".join(A[i] for i in q),"heldout_pairs":len(pairs),"correct":hit,"elapsed_ms":(time.perf_counter()-start)*1000,"note":"timing includes Python/ctypes; toy corpus not independent"},ensure_ascii=False))
if __name__=="__main__": main()
