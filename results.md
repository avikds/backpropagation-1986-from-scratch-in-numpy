# Results

```
[1] backward pass on a 5-4-3-2 net, 7 cases: every dE/dw matches a numerical derivative (largest gap below 1e-7): True

[2] mirror symmetry: 6 inputs, 2 hidden units, 1 output; all 64 patterns each sweep; epsilon = 0.1, alpha = 0.9;
    starting weights uniform in [-0.3, 0.3]; learned = every output within 0.2 of its target
    8 of the 64 patterns are symmetric
    seed 10: learned after 1358 sweeps (the paper's run took 1,425)
    weights from the inputs (the midpoint is between inputs 3 and 4):
      hidden unit 1:    4.3   -2.2    8.5   -8.5    2.1   -4.3   bias  -1.8
      hidden unit 2:   -4.2    2.1   -8.3    8.3   -2.1    4.2   bias  -1.8
      output unit:   weights -10.3 and -10.4, bias 4.4
    mirror images equal in size and opposite in sign (largest gap / largest weight): 0.000 and 0.000
    sizes of the three weights on one side, divided by the smallest: 1.00 : 1.98 : 3.94   1.00 : 1.99 : 3.95
    the two hidden units are the same pattern with opposite signs (gap / largest weight): 0.018
    the 8 sums one half can send are all different (smallest gap 2.0)
    hidden biases negative: True; output bias positive: True
    output on the 8 symmetric patterns: 0.80 or more; on the other 56: 0.16 or less

    20 seeds of the same setup:
      learned within 1,425 sweeps: 5; within 5,000 sweeps: 13
      the rest (7) answer 'not symmetric' for every pattern: True
      weight ratios of the solutions: 1:2:4 in 8, another set of distinct sums in 5
    two hidden units that start with equal weights (seed 1 otherwise): still equal after 3,000 sweeps: True; learned: False

[3] family trees: 104 (person 1, relationship) cases with 112 answers in all
    Colin's aunts: Jennifer, Margaret
    the paper's exact settings (epsilon 0.01, 0.2% decay) from weights in [-0.3, 0.3], 1,500 sweeps:
      training cases answered: 0 of 100, error 319 at the start and 41 at the end
    this project's settings (epsilon 0.05, 0.05% decay, weights in [-1, 1]), 1,500 sweeps, 10 runs,
    each holding out 4 random cases:
      training cases answered: 982 of 1000; held-out cases answered: 23 of 40
      (a case counts only when every one of the 24 outputs is on the right side of 0.5)

    run 8: the 6 units that encode person 1 (weights from the 24 people)
    score = |correlation| between a unit's 24 weights and a feature of the people
      unit 1: nationality 0.75   generation 0.19
      unit 2: nationality 0.89   generation 0.01
      unit 3: nationality 0.04   generation 0.77
      unit 4: nationality 0.80   generation 0.07
      unit 5: nationality 0.16   generation 0.19
      unit 6: nationality 0.04   generation 0.91
    unit 2 carries nationality; its weights (+ excitatory, - inhibitory, . small):
      English  +.+.+++++.++   Chr And Art Jam Cha Col Pen Chr Vic Jen Mar Cha
      Italian  .---------.-   Rob Pie Emi Mar Tom Alf Mar Fra Luc Ang Gin Sop
      mean weight: English +1.0, Italian -1.0
    unit 6 carries generation; its weights (+ excitatory, - inhibitory, . small):
      English  ++...-++..--   Chr And Art Jam Cha Col Pen Chr Vic Jen Mar Cha
      Italian  ++-..-++..--   Rob Pie Emi Mar Tom Alf Mar Fra Luc Ang Gin Sop
      mean weight: generation 1 +1.9, generation 2 -0.4, generation 3 -2.7
    held-out cases in run 8:
      Margaret    niece     answer Charlotte            net says Charlotte
      Charlotte   father    answer James                net says James
      James       father    answer Andrew               net says Andrew
      Christine   son       answer James                net says James
```
