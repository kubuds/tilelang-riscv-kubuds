import numpy as np
D="/work/mahiru/tl-campaign/work/w57"
for n in (128,256,512,1024):
    b=np.load(f"{D}/base_n{n}_logits.npy"); w=np.load(f"{D}/w57_n{n}_logits.npy")
    bi=np.load(f"{D}/base_n{n}_ids.npy"); wi=np.load(f"{D}/w57_n{n}_ids.npy")
    md=[float(np.abs(b[i]-w[i]).max()) for i in range(len(b))]
    same=np.array_equal(bi,wi)
    print(f"N={n} steps {len(b)} maxdiff step0 {md[0]:.4f} max {max(md):.4f} ids_same {same}")
    if not same:
        k=int(np.where(bi!=wi)[0][0]); print(f"  first id diff at step {k}: base {bi[k]} w57 {wi[k]}")
        for tag,l in (("base",b[k]),("w57",w[k])):
            idx=np.argpartition(l,-2)[-2:]; idx=idx[np.argsort(l[idx])[::-1]]
            print(f"  {tag} top2 {idx[0]}={l[idx[0]]:.4f} {idx[1]}={l[idx[1]]:.4f} gap {l[idx[0]]-l[idx[1]]:.4f} argmax {int(l.argmax())}")
