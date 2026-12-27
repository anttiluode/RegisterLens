"""RegisterLens: why the 18 Dec silent register copies but cannot compose. See PREDICTIONS.md.

    python3.13 registerlens.py            (Qwen3-1.7B, GPU, a few minutes)
"""
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PAM = os.path.join(HERE, "..", "ProceduralAImemory")
sys.path.insert(0, PAM)
import data as Dt          # noqa: E402
import lm as L             # noqa: E402
import procedures as P     # noqa: E402

BLOCKS = [12, 14, 16, 20, 24, 27]
COMPS = ["opposite twice", "young of female", "past of opposite", "opposite of past"]
LAMS = [1e-3, 1e-2, 1e-1]


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fit_registers(m):
    """fit_register from ProceduralAImemory, step for step (same rng use), but keeping a ridge register per block."""
    lm = m.lm
    with open(os.path.join(PAM, "data", "words.json"), encoding="utf-8") as f:
        words = json.load(f)["w"]
    banned = {w.lower() for fam in Dt.SEQUENCES.values() for w in fam[0]}
    banned |= {w.lower() for pairs in Dt.R.values() for x, y, _ in pairs for w in (x, y)}
    banned |= {w.lower() for c in Dt.COMPOSITES.values() for x, acc in c["items"] for w in [x] + acc}
    m.vocab = [w for w in words if w.isalpha() and w.lower() not in banned][:m.a.vocab]
    perm = m.rng.permutation(len(m.vocab))
    n8 = max(len(perm) // 8, 8)
    test = [m.vocab[i] for i in perm[:n8]]
    val = [m.vocab[i] for i in perm[n8:2 * n8]]
    fit = [m.vocab[i] for i in perm[2 * n8:]]
    src = {}
    for name, ws in (("fit", fit), ("val", val), ("test", test)):
        rows = [m.op_frame("same", m.copy_demos({w}), w) for w in ws]
        r = m.run(rows, read=BLOCKS)
        ok = np.array([m.hit(t, [w]) for t, w in zip(r["top"], ws)])
        src[name] = (ws, r["states"], ok)
    fw, fs, fok = src["fit"]
    Y = m.word_states([w for w, o in zip(fw, fok) if o])
    vw, vs, _ = src["val"]
    tw, ts, tok = src["test"]
    m._fit = dict(fs=fs, fok=fok, Y=Y, vw=vw, vs=vs, tw=tw, ts=ts)
    regs, info = {}, {}
    for l in BLOCKS:
        best = None
        for lam in LAMS:
            W, xm, ym = P.ridge(fs[l][fok], Y, lam)
            acc = m.copy_fidelity(vw, (vs[l] - xm) @ W + ym)
            if best is None or acc > best[0]:
                best = (acc, lam, W, xm, ym)
        acc, lam, W, xm, ym = best
        regs[l] = (l, W.astype(np.float32), xm.astype(np.float32), ym.astype(np.float32))
        info[l] = dict(ridge=lam, copy_val=acc, copy_test=m.copy_fidelity(tw, m.to_register(ts[l], regs[l])))
        say(f"register from block {l}: ridge {lam}, copy val {acc:.3f}, test {info[l]['copy_test']:.3f}")
    info["copy_as_text"] = float(np.mean(tok))
    info["fit_words"] = int(fok.sum())
    return regs, info


@torch.no_grad()
def readouts(m, rows, writes, w_ids, a_ids):
    """Forward each slot frame with `writes` (vectors or None) at the slot after block m.read.
    -> now (logit of w at the slot), copy (logit of w at the end), answer (logit of the answer at the end), top."""
    lm = m.lm
    n = len(rows)
    out = {k: np.zeros(n, np.float32) for k in ("now", "copy", "answer")}
    top = np.zeros(n, np.int64)
    cur = {}

    def hook(mod, i, o):
        h = P._hs(o).clone()
        for j, pos, v in cur["w"]:
            h[j, pos] = v
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
    hk = lm.layers[m.read].register_forward_hook(hook)
    try:
        by = {}
        for i, (ids, _) in enumerate(rows):
            by.setdefault(len(ids), []).append(i)
        for part in by.values():
            cur["w"] = [(j, rows[i][1], torch.as_tensor(writes[i], device=lm.dev, dtype=lm.dtype))
                        for j, i in enumerate(part) if writes[i] is not None]
            x = torch.tensor([rows[i][0] for i in part], device=lm.dev)
            hs = lm.model.model(input_ids=x, use_cache=False).last_hidden_state
            for j, i in enumerate(part):
                pos = rows[i][1]
                ls = lm.model.lm_head(hs[j, [pos, -1]]).float()
                out["now"][i] = ls[0, w_ids[i]]
                out["copy"][i] = ls[1, w_ids[i]]
                out["answer"][i] = ls[1, a_ids[i]]
                top[i] = int(ls[1].argmax())
    finally:
        hk.remove()
    return out, top


def run_comps(m, regs):
    lm = m.lm
    res = {}
    for name in COMPS:
        spec = Dt.COMPOSITES[name]
        items = spec["items"]
        xs = [x for x, _ in items]
        m.rng = np.random.default_rng(1)
        (c1, d1), (c2, d2) = [(Dt.CUES[o], m.rel_demos(o)) for o in spec["ops"]]
        rows1 = [m.op_frame(c1, d1(x), x) for x in xs]
        r1 = m.run(rows1, read=BLOCKS)
        ws = [w or "thing" for w in m.decode(rows1)]
        op2 = spec["ops"][1]

        def demos2(x, w, acc):
            avoid = {x.lower(), w.lower()} | {y.lower() for y in acc}
            pairs = [(u, v) for u, v, _ in Dt.R[op2] if u.lower() not in avoid and v.lower() not in avoid]
            idx = m.rng.choice(len(pairs), size=min(5, len(pairs)), replace=False)
            return [pairs[i] for i in idx]
        rows2 = [m.op_frame(c2, demos2(x, w, acc), None) for (x, acc), w in zip(items, ws)]
        rowsc = [m.op_frame("same", m.copy_demos({w, x}), None) for x, w in zip(xs, ws)]
        w_ids = [lm.first(w) for w in ws]
        a_ids = [lm.first(acc[0]) for _, acc in items]
        writes = {"base": [None] * len(xs), "orc": list(m.word_states(ws))}
        for l, R in regs.items():
            writes[f"reg{l}"] = list(m.to_register(r1["states"][l], R))
        rec = {"intermediate": ws}
        for k, wr in writes.items():
            ro, top = readouts(m, rows2, wr, w_ids, a_ids)
            _, ctop = readouts(m, rowsc, wr, w_ids, w_ids)
            rec[k] = dict(acc=float(np.mean([m.hit(t, acc) for t, (_, acc) in zip(top, items)])),
                          copy_acc=float(np.mean([int(t) == i for t, i in zip(ctop, w_ids)])),
                          **{q: v.tolist() for q, v in ro.items()})
        res[name] = rec
        say(f"{name:18s} " + "  ".join(f"{k} {rec[k]['acc']:.2f}/{rec[k]['copy_acc']:.2f}" for k in writes))
    return res


def score(res, regs):
    keys = ["orc"] + [f"reg{l}" for l in regs]
    out = {}
    for k in keys:
        o = {"acc": float(np.mean([res[c][k]["acc"] for c in COMPS])),
             "copy_acc": float(np.mean([res[c][k]["copy_acc"] for c in COMPS]))}
        for q in ("now", "copy", "answer"):
            num = sum(np.sum(np.array(res[c][k][q]) - np.array(res[c]["base"][q])) for c in COMPS)
            den = sum(np.sum(np.array(res[c]["orc"][q]) - np.array(res[c]["base"][q])) for c in COMPS)
            o[q] = float(num / den)
        out[k] = o
    return out


def main():
    say("loading Qwen3-1.7B ...")
    lm = L.load()
    a = SimpleNamespace(seed=0, vocab=3000, lams=LAMS, tiny=False)
    m = P.Machine(lm, a, HERE)
    regs, info = fit_registers(m)
    res = run_comps(m, regs)
    sc = score(res, regs)
    from scipy.stats import spearmanr
    ks = [f"reg{l}" for l in [12, 14, 16, 20, 24]]
    accs = [sc[k]["acc"] for k in ks]
    verdict = dict(
        C1=dict(reg20=sc["reg20"]["copy_acc"], orc=sc["orc"]["copy_acc"],
                holds=bool(sc["reg20"]["copy_acc"] >= .8 and sc["orc"]["copy_acc"] >= .8)),
        P1=dict(now=sc["reg20"]["now"], copy=sc["reg20"]["copy"], answer=sc["reg20"]["answer"],
                holds=bool(sc["reg20"]["now"] >= .7 and sc["reg20"]["copy"] >= .7 and sc["reg20"]["answer"] <= .5)),
        P2=dict(mid=float(np.mean([sc[f"reg{l}"]["acc"] for l in (12, 14, 16)])), reg20=sc["reg20"]["acc"],
                copy_mid=[info[l]["copy_test"] for l in (12, 14, 16)]),
        P3=dict(answer_rho=float(spearmanr([sc[k]["answer"] for k in ks], accs)[0]),
                now_rho=float(spearmanr([sc[k]["now"] for k in ks], accs)[0])))
    p2 = verdict["P2"]
    p2["holds"] = bool(p2["mid"] - p2["reg20"] >= .15 and min(p2["copy_mid"]) >= .9)
    verdict["P3"]["holds"] = bool(verdict["P3"]["answer_rho"] >= .8 and verdict["P3"]["now_rho"] < .5)
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    with open(os.path.join(HERE, "runs", "results.json"), "w", encoding="utf-8") as f:
        json.dump(dict(registers={str(k): v for k, v in info.items()}, comps=res, scores=sc, verdict=verdict),
                  f, indent=1)
    say("scores (pooled effect ratio vs oracle; acc = mean over the 4 compositions)")
    for k, o in sc.items():
        say(f"  {k:6s} acc {o['acc']:.3f}  copy-acc {o['copy_acc']:.3f}  now {o['now']:.2f}  copy {o['copy']:.2f}  answer {o['answer']:.2f}")
    say(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
