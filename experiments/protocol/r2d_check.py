"""R2d's check on its compute figure (reported, not judged; written after the verdict): the kernels run eagerly and correctly on the filled K2 file, and what a token costs with nothing managing the page cache."""
import sys, time, statistics, os, glob
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python")); sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests"))
import numpy as np
from kansai import _core as core, llm
from _kquant_ref import ref_dequant
g_=glob.glob(os.path.expanduser("~/KansaiData/r2d/k2/*00001-of*"))[0]
m=llm.load(g_); g=m.gguf
L=m.layers[20].moe
w=L.gate_up[0]
print(w.shape,w.format)
x=np.random.default_rng(1).normal(size=(1,7168)).astype(np.float32)
X=core.from_bytes(x.tobytes(),"float32",[1,7168])
for mode in (True,False):
    core.set_packed_int8_activations(mode)
    ts=[]
    for _ in range(20):
        t=time.perf_counter(); y=w.matmul(X); v=y.tolist(); ts.append(time.perf_counter()-t)
    print("int8" if mode else "exact","matmul+tolist %.2f ms, %.1f G weights/s"%(statistics.median(ts)*1e3,w.shape[0]*w.shape[1]/statistics.median(ts)/1e9))
    # correctness: against numpy dequantized product of the gate part alone
    if mode: got=np.array(v[:2048])
core.set_packed_int8_activations(True)
t=g.tensors["blk.20.ffn_gate_exps.weight"]; n=t.nbytes//384
raw=np.frombuffer(t.file.read(t.offset,n),np.uint8).reshape(2048,7168//256,84)
W=ref_dequant("gguf_q2_k",raw).reshape(2048,7168)
ref=(x.astype(np.float64)@W.T)[0]
print("relative error against the float64 product %.2e; norm of output %.3f; share of nonzero %.3f"%(np.abs(got-ref).max()/np.abs(ref).max(),np.linalg.norm(ref),(ref!=0).mean()))
print("gate_up parts?", getattr(w,'is_composite',None))
# a whole token, including logits read out, against one with a real data dependency on the head
c=m.new_cache(4)
for L_ in m.layers:
    if L_.moe is not None:
        def f(orig,s=L_.moe.scale):
            return lambda h,top:[[(e,s/8) for e in range(8)] for _ in orig(h,top)]
        L_.moe.picks=f(L_.moe.picks)
for k in range(3):
    t0=time.perf_counter(); lg=m.forward([k+1],c); a=time.perf_counter(); v=lg.tolist(); b=time.perf_counter()
    print("token %d forward %.3fs, read out logits %.3fs (warm or not), distinct logits %d of %d, std %.4f"%(k,a-t0,b-a,len(set(v[:4096])),4096,np.std(v)))
