# The experiment in plain words

A plain-language companion to `OVERVIEW.md` (background and theory) and `RESULTS.md` (numbers and sources). Written 2026-12-06.

Contents:
1. The variants: what each one is, what question it answers, and why D and G differ in parameter count.
2. The initialisation results (Q1): what they mean.

---

## 1. The variants

Every variant uses the same encoder, decoder, data and training settings. Only the 6 processor blocks change, and each block is a space-attention block followed by a time-attention block. The definitions are in `walrus/models/u1/variants.py`.

### 1.1 The settings that differ

Each variant is a choice of six settings:

| Variant | Weights | Before attention | Feed-forward activation | q/k norm | Residual | Layer-scale |
| --- | --- | --- | --- | --- | --- | --- |
| A | Walrus's own | RMSGroupNorm | SwiGLU | LayerNorm | yes | yes |
| B | Walrus's own | nothing | SwiGLU | LayerNorm | no | no |
| C | U(1) | U(1) RMS norm | radial tanh | head RMS | yes | yes |
| D | U(1) | radial tanh | radial tanh | head RMS | no | no |
| E | U(1) | radial tanh | radial tanh | head RMS | yes | no |
| G | unconstrained | radial tanh | radial tanh | head RMS | no | no |
| G2 | unconstrained | element-wise tanh | element-wise tanh | head RMS | no | no |

What each setting does to the symmetry:
- Weights.
  - U(1) weights are built from $2 \times 2$ blocks $\begin{pmatrix} a & -b \\ b & a \end{pmatrix}$ and have no bias. Each block acts on a pair of channels like multiplying a complex number, so rotating every pair by the same angle commutes with the layer.
  - Unconstrained weights have the same shape but no such structure.
  - A bias is a fixed direction, so it would break the symmetry.
- Before attention.
  - Walrus's RMSGroupNorm scales each channel on its own. The two halves of a pair get different factors, which breaks the symmetry.
  - The U(1) RMS norm scales a pair as one unit, which keeps it.
  - Radial tanh, $\phi(z) = \tanh(|z|)\, z/|z|$, shrinks each pair's length and keeps its angle, so it is symmetric. It also plays Iqbal's role of the nonlinearity between layers.
- Feed-forward activation.
  - SwiGLU gates each channel separately, so it breaks the symmetry.
  - Radial tanh keeps it.
  - Element-wise tanh squashes each channel separately, so it breaks it.
- q/k norm.
  - Attention scores are dot products $q \cdot k$. Rotating $q$ and $k$ by the same angle leaves the scores unchanged, so attention itself is fine.
  - LayerNorm subtracts a mean over channels and adds a bias, which breaks the symmetry. Head RMS rescales the whole head by one number, which keeps it.
  - RoPE rotates the same channel pairs, so it commutes with the symmetry rotation. This is why `head_dim` must be divisible by 8.
- Residual and layer-scale.
  - Adding the input back keeps the symmetry, so both are allowed.
  - They are switched off in D and G because Iqbal's theory describes a plain stack $z^{l+1} = W \phi(z^l)$, and a residual changes that picture.

### 1.2 What each variant is for

- A, Walrus unchanged.
  - The reference for how good the model can be on this data.
  - A test copies the weights from Walrus's own classes and checks that the output is bit-identical, so A is truly Walrus.
  - Status: running (job 19586461).
- B, Walrus with its stabilisers removed: no norm, no residual, no layer-scale.
  - It asks whether a deep network without these trains at all here.
  - If B trained as well as D, D's success would not be due to the symmetry.
  - Status: not run.
- C, Walrus made symmetric while keeping its stabilisers: a symmetric norm, a residual and layer-scale.
  - It asks what the symmetry constraint costs in an otherwise normal, safe architecture.
  - It has about half A's processor parameters.
  - It starts from PyTorch's default weight size, $\sigma_w = 1/\sqrt{3}$, so the only difference from A is the constraint.
  - Status: not run.
- D, Iqbal's network inside a transformer: U(1) weights, radial tanh, and nothing else to keep it stable.
  - The main test: can the symmetry alone carry signal and gradients through depth well enough to train? The carrier is the Goldstone mode seen at initialisation (section 2.2).
  - Status: running at $\sigma_w = 1.33$ (job 19586462).
- G, D's control.
  - It is identical to D except that the weights are unconstrained, so the radial tanh no longer protects anything. At initialisation it failed the rotation test: $|C|$ fell to 0.07–0.48.
  - If D trains and G does not, the symmetry is what made the difference.
  - G has twice D's processor parameters (2,884,160 against 1,442,368 per block). That favours G, so a D win is the stronger result.
  - Status: running at $\sigma_w = 1.33$ (job 19586463).
- E, D plus a residual.
  - The test for the token-collapse risk (section 2.4). At initialisation D's 1,056 spatial tokens became 97–100% alike by block 6, and the residual keeps passing each token's own input forward.
  - If D fails and E succeeds, the collapse was the cause rather than the symmetry idea.
  - It has no layer-scale, so its blocks do not start as near-identity the way A's do.
  - Status: not run.
- G2, the fully generic version of G with element-wise tanh everywhere.
  - G still has the symmetric activation, only paired with unconstrained weights. G2 has no pairing structure at all, so it is the closest thing to an ordinary un-normalised tanh network.
  - Optional, as agreed (PLAN.md §7). It matters only if G turns out surprisingly well.

### 1.3 The comparisons that matter

- D against G: does the symmetry help? This is the headline result.
- D against E: is token collapse what limits D?
- D against B: is it the symmetry, or does this data simply tolerate deep networks without stabilisers?
- C against A: what does the constraint cost when the usual stabilisers are kept?
- D or E against A: how far is the symmetric network from real Walrus?

The runs going now (A, D, G) answer the first question and give the A reference. Which of B, C and E come next depends on how D does.

### 1.4 Why D and G have different numbers of parameters

Every linear layer in the processor has the same shape in D and G. They differ in how many of the matrix entries are free.
- A U(1) layer is built from $2 \times 2$ blocks
  $$\begin{pmatrix} a & -b \\ b & a \end{pmatrix},$$
  so each block has 2 free numbers ($a$, $b$) for its 4 entries. That is the constraint that makes the layer commute with rotating every channel pair: it is multiplication by the complex number $a + ib$.
- G's layers are ordinary real matrices of the same shape, so each $2 \times 2$ block has 4 free numbers.
- So every weight matrix in D has exactly half of G's free parameters.

Per processor block, with hidden size 512 and MLP size 768, the matrix sizes for G are:

| Layer | Shape | Entries |
| --- | --- | --- |
| space: fused q, k, v and FF input | $512 \to 3 \cdot 512 + 768 = 2304$ | 1,179,648 |
| space: attention output | $512 \to 512$ | 262,144 |
| space: FF output | $768 \to 512$ | 393,216 |
| time: q, k, v | $512 \to 1536$ | 786,432 |
| time: output | $512 \to 512$ | 262,144 |
| total | | 2,883,584 |

- D has half of these: $2{,}883{,}584 / 2 = 1{,}441{,}792$.
- Both variants also have 576 small parameters that are not weight matrices. They are most likely the per-head norm gains and the time block's relative-position bias; the 576 is inferred from the totals and was not checked item by item.
- That gives D $= 1{,}441{,}792 + 576 = 1{,}442{,}368$ and G $= 2{,}883{,}584 + 576 = 2{,}884{,}160$ per block, which match the counts in `tests/test_u1.py`.
- Over 6 blocks: D 8,654,208 and G 17,304,960 processor parameters. The encoder and decoder (47,219,972) are the same in both.

Why we compare them like this:
- Same width and same shapes mean the same compute. D builds its full dense matrix from $a$ and $b$ before multiplying, so both do identical matrix multiplications. The timing confirms it: 0.88 s per micro-batch for each (RESULTS.md §1).
- With the shapes fixed, the only difference is the constraint, so G is "D with the constraint removed". The price is that G gets twice the parameters.
- The alternative would be a parameter-matched G at width about $512/\sqrt{2} \approx 362$. That would change the token width, the head size and the compute, and so introduce other differences.
- For reading results: if G is ahead of D, part of that could be its extra parameters rather than the missing symmetry. A parameter-matched G at the same compute is not possible with this design, but a narrower G is a possible later check if the D-against-G gap matters.

---

## 2. The initialisation results (Q1)

All of this is measured on the untrained model, before any training. It tells us whether signals and gradients can pass through it, not yet whether it learns. In short, the untrained U(1) processor behaves the way Iqbal's theory predicts. The one worry is that every spatial position ends up looking almost the same after 6 blocks. Numbers and sources are in RESULTS.md §2.

### 2.1 Transition

- $\sigma_w$ is the scale of the random starting weights.
- The order parameter is the average length of the hidden "arrows" (the channel pairs) after the last block, i.e. how much signal survives the processor.
- Iqbal's theory says there is a threshold $\sigma_c$:
  - below it, the signal shrinks to zero with depth, so the processor passes on nothing;
  - above it, the signal settles at a steady non-zero size.
- We found that threshold in our transformer. At $\sigma_w = 0.69$ almost nothing survives 6 blocks (0.0003). At 0.96 a steady 0.33 does, and at 1.33 it is 1.53. So the threshold lies between 0.69 and 0.96.
- Before measuring, we predicted roughly where it should be from how much signal the attention averaging destroys: $\sigma_c = [\alpha_t (1 + \alpha_s)]^{-1/8}$. With the measured averaging fractions this gives 0.92–0.96, inside the measured range. So we understand why the threshold sits where it does.

### 2.2 Protected phase

This is the core of Iqbal's idea, and the result to point to first.

- The same batch was run twice. In the second run, every arrow entering the processor was turned by the same angle, 1 radian.
- $C$ measures how alike the two runs' hidden states are:
  - $|C| = 1$ means one run's state is exactly a rotated copy of the other's;
  - $\arg C$ is the angle between them.
- In D, every block gives $|C| = 1.000$ and $\arg C = 1.000$. The 1-radian difference comes out of block 6 exactly as it went in, with no loss.
- This is the Goldstone mode: the symmetric network cannot erase or distort this kind of difference, so information stored that way crosses any depth.
- G is identical except that its weights are not constrained to be symmetric. It scrambles the difference: by block 6 the two runs barely line up ($|C|$ between 0.07 and 0.48).
- So the mechanism carries over to a transformer, which the paper left as an open question. This is the D-against-G contrast the whole experiment is built on, seen here at initialisation.

### 2.3 Gradients

- A deep network with no normalisation and no residual connections usually has vanishing or exploding gradients, so the early layers cannot learn.
- Above the threshold, the gradient size changes little from block 6 down to block 1 (D at 1.33: from $1.8 \times 10^{-3}$ to $2.8 \times 10^{-3}$). The training signal reaches the first block.
- Below the threshold the gradients vanish (about $10^{-8}$), as the theory says they should.

### 2.4 Concern: tokens collapse

- Each frame is split into 1,056 tokens, one per spatial patch. Token similarity measures how alike they are: 1 means every patch has the same vector.
- At the processor input it is 0.35: the patches differ, as the field differs from place to place.
- After 6 blocks it is 0.97–1.00 in both D and G. The processor has nearly erased the information about what is where.
- Why it happens:
  - Attention averages over patches, and repeated averaging makes everything alike.
  - The symmetry protects differences between whole inputs (one shared angle per sample), not differences between positions inside one input. This was risk 2 in the plan.
- Why A does not show it: Walrus's blocks start out as almost the identity, because of layer-scale and residuals. Its patches simply stay as they were.
- What it means:
  - D and G collapse equally, so this does not undermine the D-against-G comparison.
  - But a processor whose output is the same everywhere cannot help predict a spatially varying field. Training may teach the network to keep the patches apart, or it may not.
  - If D fails to train, this is the first suspect. Variant E tests it (section 1.2).

### 2.5 Choice of $\sigma_w = 1.33$

- It is the first value on the grid clearly above the threshold. The signal is solid, gradients are healthy, and different samples are still distinguishable.
- At higher $\sigma_w$, different inputs start to look unrelated: the overlap between two samples falls from 0.91 at 1.33 to 0.37 at 2.6.
- G uses the same value so that the only difference between them stays the weight constraint. By the same criteria it is also G's own best value.
- The rule was fixed before any training, so the choice cannot be tuned to favour D.

### 2.6 Learning-rate schedule

- PT9 starts the learning rate at a tenth of its full value and raises it over the first 10 epochs, then lowers it over the last 10.
- Our short runs are only 6 epochs. With PT9's schedule they would end before ever reaching the full learning rate of $2 \times 10^{-4}$.
- So these runs ramp up over 1 epoch (500 optimiser steps) and ramp down over the last epoch. Apart from the settings already agreed, this is the only training setting that differs from PT9.

### 2.7 Still open

Whether D trains where G fails (Q2), despite the token collapse. The three runs now in progress give a first answer; results go in RESULTS.md §3.
