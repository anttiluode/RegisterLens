"""Soft snap: does the step-1 output distribution carry anything beyond its top word? See SOFTSNAP_PREDICTIONS.md."""
import json
import os
from types import SimpleNamespace

import numpy as np

import confirm as CF
import registerlens as RL
from registerlens import Dt, L, P, say

K = 20
ARMS = ["base", "orc", "hard", "soft1", "soft2", "soft1n", "rest"]


def set_vocab(m):
    """m.vocab exactly as fit_registers builds it (needed by the copy frames)."""
    with open(os.path.join(RL.PAM, "data", "words.json"), encoding="utf-8") as f:
        words = json.load(f)["w"]
    banned = {w.lower() for fam in Dt.SEQUENCES.values() for w in fam[0]}
    banned |= {w.lower() for pairs in Dt.R.values() for x, y, _ in pairs for w in (x, y)}
    banned |= {w.lower() for c in Dt.COMPOSITES.values() for x, acc in c["items"] for w in [x] + acc}
    m.vocab = [w for w in words if w.isalpha() and w.lower() not in banned][:m.a.vocab]


def candidates(m, rows1):
    """Per row: [(word, logprob)] over the top-K next tokens, alphabetic only, best first."""
    r = m.run(rows1, keep=K)
    out = []
    for ids, lps in zip(r["keep_ids"], r["keep_lp"]):
        seen = {}
        for t, lp in zip(ids.tolist(), lps.tolist()):
            w = m.lm.word(t).strip()
            if w.isalpha() and w.lower() not in seen:
                seen[w.lower()] = (w, lp)
        out.append(list(seen.values()) or [("thing", 0.0)])
    return out


def mix(m, cands, T, drop_top=False):
    c = cands[1:] if drop_top and len(cands) > 1 else cands
    S = m.word_states([w for w, _ in c])
    lp = np.array([l for _, l in c]) / T
    p = np.exp(lp - lp.max())
    p /= p.sum()
    return (p[:, None] * S).sum(0), p


def arms_for(m, ws, cands):
    hard = m.word_states([c[0][0] for c in cands])
    soft1, soft2, soft1n, rest, top_mass = [], [], [], [], []
    for i, c in enumerate(cands):
        s1, p = mix(m, c, 1.0)
        top_mass.append(float(p[0]))
        soft1.append(s1)
        soft2.append(mix(m, c, 2.0)[0])
        soft1n.append(s1 * np.linalg.norm(hard[i]) / max(np.linalg.norm(s1), 1e-6))
        rest.append(mix(m, c, 1.0, drop_top=True)[0])
    return dict(base=[None] * len(ws), orc=list(m.word_states(ws)), hard=list(hard), soft1=soft1, soft2=soft2,
                soft1n=soft1n, rest=rest), top_mass


def evaluate(m, name, items, rows1, rows2_fn, xs):
    lm = m.lm
    ws = [w or "thing" for w in m.decode(rows1)]
    cands = candidates(m, rows1)
    rows2 = rows2_fn(ws)
    rowsc = [m.op_frame("same", m.copy_demos({w, x}), None) for x, w in zip(xs, ws)]
    w_ids = [lm.first(w) for w in ws]
    a_ids = [lm.first(acc[0]) for _, acc in items]
    writes, top_mass = arms_for(m, ws, cands)
    rec = dict(intermediate=ws, hard_word=[c[0][0] for c in cands], top_mass=float(np.mean(top_mass)))
    for k in ARMS:
        _, top = RL.readouts(m, rows2, writes[k], w_ids, a_ids)
        _, ctop = RL.readouts(m, rowsc, writes[k], w_ids, w_ids)
        hits = [m.hit(t, acc) for t, (_, acc) in zip(top, items)]
        rec[k] = dict(acc=float(np.mean(hits)), hits=hits,
                      copy_acc=float(np.mean([int(t) == i for t, i in zip(ctop, w_ids)])))
    miss = [i for i, h in enumerate(rec["hard"]["hits"]) if not h]
    rec["rescue"] = {k: (sum(rec[k]["hits"][i] for i in miss), len(miss)) for k in ("soft1", "soft2", "soft1n", "rest")}
    say(f"{name:24s} top-mass {rec['top_mass']:.2f}  " + "  ".join(f"{k} {rec[k]['acc']:.2f}" for k in ARMS))
    return rec


def main():
    say("loading Qwen3-1.7B ...")
    lm = L.load()
    res = {}
    # the four compositions of run 1: frames built as in registerlens.run_comps
    m = P.Machine(lm, SimpleNamespace(seed=0, vocab=3000, lams=RL.LAMS, tiny=False), RL.HERE)
    set_vocab(m)
    for name in RL.COMPS:
        spec = Dt.COMPOSITES[name]
        items = spec["items"]
        xs = [x for x, _ in items]
        m.rng = np.random.default_rng(1)
        (c1, d1), (c2, d2) = [(Dt.CUES[o], m.rel_demos(o)) for o in spec["ops"]]
        rows1 = [m.op_frame(c1, d1(x), x) for x in xs]
        op2 = spec["ops"][1]

        def rows2_fn(ws, items=items, op2=op2, c2=c2):
            out = []
            for (x, acc), w in zip(items, ws):
                avoid = {x.lower(), w.lower()} | {y.lower() for y in acc}
                pairs = [(u, v) for u, v, _ in Dt.R[op2] if u.lower() not in avoid and v.lower() not in avoid]
                idx = m.rng.choice(len(pairs), size=min(5, len(pairs)), replace=False)
                out.append(m.op_frame(c2, [pairs[i] for i in idx], None))
            return out
        res[name] = evaluate(m, name, items, rows1, rows2_fn, xs)
    # the three held-out compositions of run 3
    m = P.Machine(lm, SimpleNamespace(seed=CF.SEED, vocab=3000, lams=RL.LAMS, tiny=False), RL.HERE)
    set_vocab(m)
    for name, (items, f1, f2) in CF.comps(m).items():
        xs = [x for x, _ in items]
        rows1 = [f1(i, x) for i, (x, _) in enumerate(items)]

        def rows2_fn(ws, items=items, f2=f2):
            return [f2(i, x, w, acc) for i, ((x, acc), w) in enumerate(zip(items, ws))]
        res[name] = evaluate(m, name, items, rows1, rows2_fn, xs)
    C = list(res)
    mean = {k: dict(acc=float(np.mean([res[c][k]["acc"] for c in C])),
                    copy_acc=float(np.mean([res[c][k]["copy_acc"] for c in C]))) for k in ARMS}
    wins = {k: sum(res[c][k]["acc"] > res[c]["hard"]["acc"] for c in C) for k in ("soft1", "soft2", "soft1n")}
    gain = {k: mean[k]["acc"] - mean["hard"]["acc"] for k in wins}
    rescue = {k: [sum(res[c]["rescue"][k][0] for c in C), sum(res[c]["rescue"][k][1] for c in C)]
              for k in ("soft1", "soft2", "soft1n", "rest")}
    v = dict(S1=dict(gap=gain["soft1"], holds=bool(abs(gain["soft1"]) <= .03)),
             S2=dict(gap=gain["soft2"], holds=bool(gain["soft2"] <= -.05)),
             S3=dict(rest=mean["rest"]["acc"], holds=bool(mean["rest"]["acc"] < .15)),
             beyond_word=bool(any(gain[k] >= .05 and wins[k] >= 5 for k in wins)),
             wins=wins, gain=gain, rescue=rescue,
             top_mass=float(np.mean([res[c]["top_mass"] for c in C])))
    with open(os.path.join(RL.HERE, "runs", "softsnap.json"), "w", encoding="utf-8") as f:
        json.dump(dict(comps=res, means=mean, verdict=v), f, indent=1)
    for k, o in mean.items():
        say(f"  {k:7s} compose {o['acc']:.3f}  copy-of-computed {o['copy_acc']:.3f}")
    say(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
