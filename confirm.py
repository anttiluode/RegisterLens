"""Held-out confirmation of the block-24 mixed register. See CONFIRM_PREDICTIONS.md."""
import json
import os
from types import SimpleNamespace

import numpy as np

import mixed as MX
import registerlens as RL
from registerlens import Dt, L, P, say

SRC = [20, 24, 27]
SEED = 7
COMPARATIVE = [("green", "greener"), ("sweet", "sweeter"), ("fresh", "fresher"), ("calm", "calmer"),
               ("proud", "prouder"), ("neat", "neater"), ("plain", "plainer"), ("fair", "fairer"),
               ("wild", "wilder"), ("mild", "milder")]
PLURAL = [("book", "books"), ("box", "boxes"), ("city", "cities"), ("child", "children"), ("knife", "knives"),
          ("church", "churches"), ("tree", "trees"), ("apple", "apples"), ("story", "stories"), ("bus", "buses")]
CMP_ITEMS = [("big", ["smaller"]), ("tall", ["shorter"]), ("wide", ["narrower"]), ("thick", ["thinner"]),
             ("heavy", ["lighter"]), ("deep", ["shallower"]), ("hot", ["colder"]), ("warm", ["cooler"]),
             ("wet", ["drier", "dryer"]), ("hard", ["softer"]), ("rough", ["smoother"]), ("loud", ["quieter"]),
             ("bright", ["darker"]), ("fast", ["slower"]), ("full", ["emptier"]), ("clean", ["dirtier"]),
             ("sharp", ["duller"]), ("strong", ["weaker"]), ("rich", ["poorer"]), ("early", ["later"])]
PL_ITEMS = [("cow", ["calves"]), ("horse", ["foals"]), ("sheep", ["lambs"]), ("goat", ["kids"]),
            ("pig", ["piglets"]), ("duck", ["ducklings"]), ("goose", ["goslings"]), ("dog", ["puppies"]),
            ("cat", ["kittens"]), ("bear", ["cubs"]), ("wolf", ["pups"]), ("deer", ["fawns"]),
            ("kangaroo", ["joeys"]), ("frog", ["tadpoles"]), ("swan", ["cygnets"]), ("owl", ["owlets"]),
            ("eagle", ["eaglets"]), ("seal", ["pups"])]
INTER = ["small", "short", "narrow", "thin", "light", "shallow", "cold", "cool", "dry", "soft", "smooth", "quiet",
         "dark", "slow", "empty", "dirty", "dull", "weak", "poor", "late", "calf", "foal", "lamb", "kid", "piglet",
         "duckling", "gosling", "puppy", "kitten", "cub", "pup", "fawn", "joey", "tadpole", "cygnet", "owlet", "eaglet"]


def demos_from(pairs, m, avoid, k=5):
    ok = [(u, v) for u, v in pairs if u.lower() not in avoid and v.lower() not in avoid]
    idx = m.rng.choice(len(ok), size=min(k, len(ok)), replace=False)
    return [ok[i] for i in idx]


def comps(m):
    """name -> (items, step1 frame fn(x), step2 frame fn(x, w, acc))."""
    nxt = []
    for fam in Dt.SEQ_TEST:
        for x in Dt.SEQUENCES[fam][0]:
            y = Dt.step(fam, x, 2)
            if y:
                nxt.append((fam, x, y))

    def av(x, w, acc):
        return {x.lower(), w.lower()} | {a.lower() for a in acc}
    return {
        "comparative of opposite": (CMP_ITEMS,
            lambda i, x: m.op_frame(Dt.CUES["opposite"], m.rel_demos("opposite")(x), x),
            lambda i, x, w, acc: m.op_frame("grell", demos_from(COMPARATIVE, m, av(x, w, acc)), None)),
        "plural of young": (PL_ITEMS,
            lambda i, x: m.op_frame(Dt.CUES["young"], m.rel_demos("young")(x), x),
            lambda i, x, w, acc: m.op_frame("tov", demos_from(PLURAL, m, av(x, w, acc)), None)),
        "next of next": ([(x, [y]) for _, x, y in nxt],
            lambda i, x: m.op_frame(Dt.NEXT_CUE, m.next_demos(nxt[i][0])(x), x),
            lambda i, x, w, acc: m.op_frame(Dt.NEXT_CUE, m.next_demos(nxt[i][0])(w), None)),
    }


def main():
    say("loading Qwen3-1.7B ...")
    lm = L.load()
    m = P.Machine(lm, SimpleNamespace(seed=SEED, vocab=3000, lams=RL.LAMS, tiny=False), RL.HERE)
    C = comps(m)
    step1 = {}
    for name, (items, f1, _) in C.items():
        rows1 = [f1(i, x) for i, (x, _) in enumerate(items)]
        r1 = m.run(rows1, read=SRC)
        ws = [w or "thing" for w in m.decode(rows1)]
        step1[name] = (r1, ws)
        say(f"{name}: step-1 intermediates {ws[:6]} ...")
    # ban: old compositions, run-1 intermediates, every new item / intermediate / answer, all young pairs
    run1 = json.load(open(os.path.join(RL.HERE, "runs", "results.json"), encoding="utf-8"))
    banned = set()
    for c in Dt.COMPOSITES.values():
        for x, acc in c["items"]:
            banned |= {x.lower(), *[a.lower() for a in acc]}
    for c in RL.COMPS:
        banned |= {w.lower() for w in run1["comps"][c]["intermediate"]}
    for name, (items, _, _) in C.items():
        for x, acc in items:
            banned |= {str(x).lower(), *[str(a).lower() for a in acc]}
        banned |= {w.lower() for w in step1[name][1]}
    banned |= {w.lower() for w in INTER}
    banned |= {w.lower() for x, y, _ in Dt.R["young"] for w in (x, y)}
    # registers: copy-only and mixed, the mixed.py recipe unchanged
    RL.BLOCKS = SRC
    regs_copy, info_copy = RL.fit_registers(m)
    F = m._fit
    rows = MX.op_rows(m, banned)
    r = m.run([fr for fr, _ in rows], read=SRC)
    ok = np.array([m.hit(t, [y]) for t, (_, y) in zip(r["top"], rows)])
    Yop = m.word_states([y for (_, y), o in zip(rows, ok) if o])
    say(f"operation rows {len(rows)}, used {int(ok.sum())}")
    regs = {f"copy{l}": regs_copy[l] for l in SRC}
    info = {f"copy{l}": info_copy[l] for l in SRC}
    info["op_rows"], info["op_used"] = len(rows), int(ok.sum())
    for l in SRC:
        X = np.concatenate([F["fs"][l][F["fok"]]] + [r["states"][l][ok]] * MX.REPEAT)
        Y = np.concatenate([F["Y"]] + [Yop] * MX.REPEAT)
        best = None
        for lam in RL.LAMS:
            W, xm, ym = P.ridge(X, Y, lam)
            acc = m.copy_fidelity(F["vw"], (F["vs"][l] - xm) @ W + ym)
            if best is None or acc > best[0]:
                best = (acc, lam, W, xm, ym)
        acc, lam, W, xm, ym = best
        regs[f"mixed{l}"] = (l, W.astype(np.float32), xm.astype(np.float32), ym.astype(np.float32))
        info[f"mixed{l}"] = dict(ridge=lam, copy_val=acc,
                                 copy_test=m.copy_fidelity(F["tw"], m.to_register(F["ts"][l], regs[f"mixed{l}"])))
        say(f"mixed {l}: ridge {lam}, copy test {info[f'mixed{l}']['copy_test']:.3f}")
    # step 2, all arms on the same frames
    res = {}
    for name, (items, _, f2) in C.items():
        r1, ws = step1[name]
        xs = [x for x, _ in items]
        rows2 = [f2(i, x, w, acc) for i, ((x, acc), w) in enumerate(zip(items, ws))]
        rowsc = [m.op_frame("same", m.copy_demos({w, x}), None) for x, w in zip(xs, ws)]
        w_ids = [lm.first(w) for w in ws]
        a_ids = [lm.first(acc[0]) for _, acc in items]
        writes = {"base": [None] * len(xs), "orc": list(m.word_states(ws))}
        for k, R in regs.items():
            writes[k] = list(m.to_register(r1["states"][R[0]], R))
        rec = {"intermediate": ws}
        for k, wr in writes.items():
            _, top = RL.readouts(m, rows2, wr, w_ids, a_ids)
            _, ctop = RL.readouts(m, rowsc, wr, w_ids, w_ids)
            rec[k] = dict(acc=float(np.mean([m.hit(t, acc) for t, (_, acc) in zip(top, items)])),
                          copy_acc=float(np.mean([int(t) == i for t, i in zip(ctop, w_ids)])))
        res[name] = rec
        say(f"{name:24s} " + "  ".join(f"{k} {rec[k]['acc']:.2f}/{rec[k]['copy_acc']:.2f}" for k in writes))
    mean = {k: dict(acc=float(np.mean([res[c][k]["acc"] for c in C])),
                    copy_acc=float(np.mean([res[c][k]["copy_acc"] for c in C]))) for k in ["orc"] + list(regs)}
    v = dict(H1=dict(mixed24=mean["mixed24"]["acc"], orc=mean["orc"]["acc"],
                     holds=bool(mean["mixed24"]["acc"] >= .75 * mean["orc"]["acc"])),
             H2=dict(mixed24=mean["mixed24"]["acc"], copy24=mean["copy24"]["acc"],
                     holds=bool(mean["mixed24"]["acc"] - mean["copy24"]["acc"] >= .15)),
             H3=dict(copy_test=info["mixed24"]["copy_test"], holds=bool(info["mixed24"]["copy_test"] >= .9)))
    v["confirmed"] = bool(v["H1"]["holds"] and v["H2"]["holds"] and v["H3"]["holds"])
    with open(os.path.join(RL.HERE, "runs", "confirm.json"), "w", encoding="utf-8") as f:
        json.dump(dict(registers=info, comps=res, means=mean, verdict=v), f, indent=1)
    for k, o in mean.items():
        say(f"  {k:8s} compose {o['acc']:.3f}  copy-of-computed {o['copy_acc']:.3f}")
    say(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
