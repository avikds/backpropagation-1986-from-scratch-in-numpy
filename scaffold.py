"""
Backpropagation (1986) from Scratch in NumPy scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Backpropagation (1986) from Scratch in NumPy (Rumelhart, Hinton and Williams).

Story: check the backward pass against numerical derivatives, then run the paper's two
experiments. Mirror symmetry: a 6-2-1 net of logistic units trained with the paper's
settings, its weights read off as equal and opposite mirror images in the ratio 1:2:4,
how often 20 seeds learn or get stuck, and what happens when two hidden units start equal.
Family trees: the paper's five-layer net on 100 of the 104 questions, the paper's exact
settings against this project's, held-out questions, and the hidden units that encode
nationality and generation. Takes well under a minute on a CPU.
"""
import numpy as np


PEOPLE = ["Christopher", "Andrew", "Arthur", "James", "Charles", "Colin",
          "Penelope", "Christine", "Victoria", "Jennifer", "Margaret", "Charlotte",
          "Roberto", "Pierro", "Emilio", "Marco", "Tomaso", "Alfonso",
          "Maria", "Francesca", "Lucia", "Angela", "Gina", "Sophia"]
RELATIONSHIPS = ["father", "mother", "husband", "wife", "son", "daughter",
                 "uncle", "aunt", "brother", "sister", "nephew", "niece"]
MALE = {"Christopher", "Andrew", "Arthur", "James", "Charles", "Colin",
        "Roberto", "Pierro", "Emilio", "Marco", "Tomaso", "Alfonso"}
COUPLES = [("Christopher", "Penelope"), ("Andrew", "Christine"), ("Arthur", "Margaret"),
           ("James", "Victoria"), ("Charles", "Jennifer"),
           ("Roberto", "Maria"), ("Pierro", "Francesca"), ("Emilio", "Gina"),
           ("Marco", "Lucia"), ("Tomaso", "Angela")]
CHILDREN = {("Christopher", "Penelope"): ["Arthur", "Victoria"],
            ("Andrew", "Christine"): ["James", "Jennifer"],
            ("James", "Victoria"): ["Colin", "Charlotte"],
            ("Roberto", "Maria"): ["Emilio", "Lucia"],
            ("Pierro", "Francesca"): ["Marco", "Angela"],
            ("Marco", "Lucia"): ["Alfonso", "Sophia"]}


def generation(person):
    """1 for the oldest couples, 3 for the grandchildren, 2 for everyone in between."""
    parents = {c for kids in CHILDREN.values() for c in kids}
    grandchildren = {c for pair, kids in CHILDREN.items() if pair[0] in parents for c in kids}
    if person in grandchildren:
        return 3
    if person in parents or any(person in pair and (pair[0] in parents or pair[1] in parents) for pair in COUPLES):
        return 2
    return 1


def signs(w, cut):
    return "".join("+" if v > cut else "-" if v < -cut else "." for v in w)


def main():
    # ---- 1. The backward pass against a numerical derivative ----
    rng = np.random.default_rng(0)
    net = init_net([5, 4, 3, 2], rng, scale=1.0)
    X = rng.uniform(0, 1, (7, 5))
    D = (rng.uniform(0, 1, (7, 2)) > 0.5).astype(float)
    grads = backward(net, forward(net, X), D)
    worst = 0.0
    for l, (W, b) in enumerate(net):
        for arr, g in ((W, grads[l][0]), (b, grads[l][1])):
            for idx in np.ndindex(arr.shape):
                old = arr[idx]
                arr[idx] = old + 1e-6
                e_plus = output_error(forward(net, X)[-1], D)[0]
                arr[idx] = old - 1e-6
                e_minus = output_error(forward(net, X)[-1], D)[0]
                arr[idx] = old
                worst = max(worst, abs((e_plus - e_minus) / 2e-6 - g[idx]))
    print("[1] backward pass on a 5-4-3-2 net, 7 cases: every dE/dw matches a numerical derivative "
          f"(largest gap below 1e-7): {worst < 1e-7}")

    # ---- 2. Mirror symmetry ----
    X, D = symmetry_data(6)
    print("\n[2] mirror symmetry: 6 inputs, 2 hidden units, 1 output; all 64 patterns each sweep; epsilon = 0.1, "
          "alpha = 0.9;\n    starting weights uniform in [-0.3, 0.3]; learned = every output within 0.2 of its target")
    print(f"    {int(D.sum())} of the 64 patterns are symmetric")
    seed = 10
    sweeps, net = sweeps_to_learn(init_net([6, 2, 1], np.random.default_rng(seed)), X, D, 0.1, 0.9, 5000)
    (W1, b1), (W2, b2) = net
    y = forward(net, X)[-1][:, 0]
    print(f"    seed {seed}: learned after {sweeps} sweeps (the paper's run took 1,425)")
    print("    weights from the inputs (the midpoint is between inputs 3 and 4):")
    for j in range(2):
        print(f"      hidden unit {j + 1}: " + " ".join(f"{v:6.1f}" for v in W1[j]) + f"   bias {b1[j]:5.1f}")
    print(f"      output unit:   weights {W2[0, 0]:.1f} and {W2[0, 1]:.1f}, bias {b2[0]:.1f}")
    p = mirror_pattern(W1)
    print(f"    mirror images equal in size and opposite in sign (largest gap / largest weight): "
          f"{p['mirror'][0]:.3f} and {p['mirror'][1]:.3f}")
    print("    sizes of the three weights on one side, divided by the smallest: "
          + "   ".join(" : ".join(f"{r:.2f}" for r in rr) for rr in p["ratios"]))
    print(f"    the two hidden units are the same pattern with opposite signs (gap / largest weight): {p['opposite']:.3f}")
    print(f"    the 8 sums one half can send are all different (smallest gap {min(p['min_gap']):.1f})")
    print(f"    hidden biases negative: {bool((b1 < 0).all())}; output bias positive: {bool(b2[0] > 0)}")
    print(f"    output on the 8 symmetric patterns: {y[D[:, 0] == 1].min():.2f} or more; "
          f"on the other 56: {y[D[:, 0] == 0].max():.2f} or less")

    print("\n    20 seeds of the same setup:")
    found = []
    stuck = 0
    shapes = {"1:2:4": 0, "other": 0}
    for s in range(20):
        t, net = sweeps_to_learn(init_net([6, 2, 1], np.random.default_rng(s)), X, D, 0.1, 0.9, 5000)
        if t is None:
            y = forward(net, X)[-1]
            stuck += bool((y < 0.5).all())
            continue
        found.append(t)
        ratios = mirror_pattern(net[0][0])["ratios"][0]
        shapes["1:2:4" if abs(ratios[1] - 2) < 0.2 and abs(ratios[2] - 4) < 0.4 else "other"] += 1
    print(f"      learned within 1,425 sweeps: {sum(t <= 1425 for t in found)}; within 5,000 sweeps: {len(found)}")
    print(f"      the rest ({20 - len(found)}) answer 'not symmetric' for every pattern: {stuck == 20 - len(found)}")
    print(f"      weight ratios of the solutions: 1:2:4 in {shapes['1:2:4']}, another set of distinct sums in {shapes['other']}")

    net = init_net([6, 2, 1], np.random.default_rng(1))
    (W1, b1), (W2, b2) = net
    W1[1], b1[1], W2[0, 1] = W1[0], b1[0], W2[0, 0]
    net, _, errors = train(net, X, D, 3000, 0.1, 0.9)
    same = bool(np.array_equal(net[0][0][0], net[0][0][1]) and net[0][1][0] == net[0][1][1])
    learned = output_error(forward(net, X)[-1], D, 0.2)[0] == 0.0
    print(f"    two hidden units that start with equal weights (seed 1 otherwise): still equal after 3,000 sweeps: {same};"
          f" learned: {learned}")

    # ---- 3. Family trees ----
    cases, X, D = family_cases()
    print(f"\n[3] family trees: {len(cases)} (person 1, relationship) cases with {int(D.sum())} answers in all")
    k = cases.index(("Colin", "aunt"))
    print("    Colin's aunts: " + ", ".join(PEOPLE[i] for i in np.flatnonzero(D[k])))
    nationality = np.array([0] * 12 + [1] * 12)
    gen = np.array([generation(p) for p in PEOPLE])

    rng = np.random.default_rng(0)
    held = rng.permutation(len(cases))[:4]
    keep = np.setdiff1d(np.arange(len(cases)), held)
    net, errors = train_family_trees(X[keep], D[keep], rng, epsilon=0.01, decay=0.002, scale=0.3)
    y = forward(net, X[keep])[-1]
    print("    the paper's exact settings (epsilon 0.01, 0.2% decay) from weights in [-0.3, 0.3], 1,500 sweeps:")
    print(f"      training cases answered: {int(((y > 0.5) == (D[keep] > 0.5)).all(axis=1).sum())} of 100, "
          f"error {errors[0]:.0f} at the start and {errors[-1]:.0f} at the end")

    print("    this project's settings (epsilon 0.05, 0.05% decay, weights in [-1, 1]), 1,500 sweeps, 10 runs,")
    print("    each holding out 4 random cases:")
    total_train, total_held, best = 0, 0, None
    show = 8
    for s in range(10):
        rng = np.random.default_rng(s)
        held = rng.permutation(len(cases))[:4]
        keep = np.setdiff1d(np.arange(len(cases)), held)
        net, errors = train_family_trees(X[keep], D[keep], rng)
        y = forward(net, X)[-1]
        right = ((y > 0.5) == (D > 0.5)).all(axis=1)
        total_train += int(right[keep].sum())
        total_held += int(right[held].sum())
        if s == show:
            best = (net, held, y)
    print(f"      training cases answered: {total_train} of 1000; held-out cases answered: {total_held} of 40")
    print("      (a case counts only when every one of the 24 outputs is on the right side of 0.5)")

    net, held, y = best
    W = net[0][0][:6, :24]
    print(f"\n    run {show}: the 6 units that encode person 1 (weights from the 24 people)")
    print("    score = |correlation| between a unit's 24 weights and a feature of the people")
    nat_s, gen_s = feature_scores(W, nationality), feature_scores(W, gen)
    for j in range(6):
        print(f"      unit {j + 1}: nationality {nat_s[j]:.2f}   generation {gen_s[j]:.2f}")
    for name, scores in (("nationality", nat_s), ("generation", gen_s)):
        j = int(np.argmax(scores))
        cut = 0.25 * np.abs(W[j]).max()
        print(f"    unit {j + 1} carries {name}; its weights (+ excitatory, - inhibitory, . small):")
        print("      English  " + signs(W[j, :12], cut) + "   " + " ".join(p[:3] for p in PEOPLE[:12]))
        print("      Italian  " + signs(W[j, 12:], cut) + "   " + " ".join(p[:3] for p in PEOPLE[12:]))
        if name == "nationality":
            groups = [("English", nationality == 0), ("Italian", nationality == 1)]
        else:
            groups = [(f"generation {g}", gen == g) for g in (1, 2, 3)]
        print("      mean weight: " + ", ".join(f"{label} {W[j, sel].mean():+.1f}" for label, sel in groups))
    print(f"    held-out cases in run {show}:")
    for k in held:
        want = ", ".join(PEOPLE[i] for i in np.flatnonzero(D[k]))
        got = ", ".join(PEOPLE[i] for i in np.flatnonzero(y[k] > 0.5)) or "nobody"
        print(f"      {cases[k][0]:<11} {cases[k][1]:<9} answer {want:<20} net says {got}")


if __name__ == "__main__":
    main()

