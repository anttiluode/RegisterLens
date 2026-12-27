"""Run 2: the mixed register (copy rows + operation-answer rows). See PREDICTIONS.md, addendum 2."""
import json
import os
from types import SimpleNamespace

import numpy as np

import registerlens as RL
from registerlens import Dt, L, P, say

SRC = [20, 24, 27]
OPS = ["female", "past", "young", "kind"]
REPEAT = 10


def op_rows(m, banned):
    """(frame, answer) for operation frames whose pair touches no composition word."""
    out = []
    for rel in OPS:
        for x, y, _ in Dt.R[rel]:
            if x.lower() in banned or y.lower() in banned:
                continue
            out.append((m.op_frame(Dt.CUES[rel], m.rel_demos(rel)(x), x), y))
    for fam in Dt.SEQ_FIT:
        for x in Dt.SEQUENCES[fam][0]:
            y = Dt.step(fam, x, 1)
            if y and x.lower() not in banned and str(y).lower() not in banned:
                out.append((m.op_frame(Dt.NEXT_CUE, m.next_demos(fam)(x), x), str(y)))
    return out


def main():
    run1 = json.load(open(os.path.join(RL.HERE, "runs", "results.json"), encoding="utf-8"))
    banned = set()
    for c in Dt.COMPOSITES.values():
        for x, acc in c["items"]:
            banned |= {x.lower(), *[a.lower() for a in acc]}
    for c in RL.COMPS:
        banned |= {w.lower() for w in run1["comps"][c]["intermediate"]}
    say("loading Qwen3-1.7B ...")
    lm = L.load()
    m = P.Machine(lm, SimpleNamespace(seed=0, vocab=3000, lams=RL.LAMS, tiny=False), RL.HERE)
    RL.BLOCKS = SRC
    regs_copy, info_copy = RL.fit_registers(m)
    F = m._fit
    rows = op_rows(m, banned)
    r = m.run([fr for fr, _ in rows], read=SRC)
    ok = np.array([m.hit(t, [y]) for t, (_, y) in zip(r["top"], rows)])
    ys = [y for (_, y), o in zip(rows, ok) if o]
    Yop = m.word_states(ys)
    say(f"operation rows: {len(rows)}, answered correctly (used): {int(ok.sum())}")
    regs, info = {}, {"op_rows": len(rows), "op_used": int(ok.sum())}
    for l in SRC:
        X = np.concatenate([F["fs"][l][F["fok"]]] + [r["states"][l][ok]] * REPEAT)
        Y = np.concatenate([F["Y"]] + [Yop] * REPEAT)
        best = None
        for lam in RL.LAMS:
            W, xm, ym = P.ridge(X, Y, lam)
            acc = m.copy_fidelity(F["vw"], (F["vs"][l] - xm) @ W + ym)
            if best is None or acc > best[0]:
                best = (acc, lam, W, xm, ym)
        acc, lam, W, xm, ym = best
        regs[l] = (l, W.astype(np.float32), xm.astype(np.float32), ym.astype(np.float32))
        info[l] = dict(ridge=lam, copy_val=acc, copy_test=m.copy_fidelity(F["tw"], m.to_register(F["ts"][l], regs[l])))
        say(f"mixed register from block {l}: ridge {lam}, copy val {acc:.3f}, test {info[l]['copy_test']:.3f}")
    res = RL.run_comps(m, regs)
    sc = RL.score(res, regs)
    s20 = sc["reg20"]
    verdict = dict(P4=dict(copy_computed=s20["copy_acc"], compose=s20["acc"], copy_test=info[20]["copy_test"],
                           holds=bool(s20["copy_acc"] >= .6 and s20["acc"] >= .4 and info[20]["copy_test"] >= .9)))
    with open(os.path.join(RL.HERE, "runs", "mixed.json"), "w", encoding="utf-8") as f:
        json.dump(dict(registers={str(k): v for k, v in info.items()}, comps=res, scores=sc, verdict=verdict), f, indent=1)
    for k, o in sc.items():
        say(f"  {k:6s} acc {o['acc']:.3f}  copy-acc {o['copy_acc']:.3f}  now {o['now']:.2f}  copy {o['copy']:.2f}  answer {o['answer']:.2f}")
    say(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
