# Backpropagation (1986) from Scratch in NumPy

Learning Representations by Back-propagating Errors (Rumelhart, Hinton and Williams, 1986), rebuilt in NumPy with every derivative written by hand. Build the paper's layered network of logistic units, its error (half the summed squared difference between actual and desired outputs), the backward pass that turns the error into a derivative for every weight, and the paper's weight change: the gradient accumulated over all cases, applied once per sweep with the acceleration term alpha. Then run the paper's two experiments. A net with two hidden units learns to detect mirror symmetry in 6 binary inputs, and you read its solution off the weights: mirror-image inputs get equal and opposite weights in the ratio 1:2:4. A five-layer net learns the relationships in two isomorphic family trees, one English and one Italian, and you find hidden units that encode nationality and generation, features that appear nowhere in its inputs, and test it on relationships it never saw. Along the way you meet the paper's warnings: a net that starts with equal weights can never break its symmetry, and a net with just enough units can get stuck.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** logistic
- [x] **2.** init_net
- [x] **3.** forward
- [x] **4.** output_error
- [x] **5.** backward
- [x] **6.** update_weights
- [x] **7.** train
- [x] **8.** symmetry_data
- [x] **9.** sweeps_to_learn
- [x] **10.** mirror_pattern
- [x] **11.** family_cases
- [x] **12.** family_net
- [x] **13.** train_family_trees
- [x] **14.** feature_scores

---

Built on Deep-ML.
