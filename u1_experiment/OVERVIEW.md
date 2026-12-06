# A U(1)-symmetric Walrus processor: overview

Written 2026-12-06. This is an explainer: what the experiment is, the theory it borrows from Iqbal et al., and how each part of a Walrus block is treated and why. The working plan, with every setting, path and step, is `PLAN.md`; the record of what was done is `LOG.md`. Where the two disagree, `PLAN.md` is the reference and this file should be updated.

---

## 1. What we are doing, in short

- Iqbal et al. (2026) show that a deep network whose hidden neurons come in pairs, and whose hidden layers all commute with rotating every pair by the same angle (a U(1) symmetry), can propagate information and gradients through 100 layers without normalisation layers or residual connections. A control with the same nonlinearity but unconstrained weights does not train.
- They test this on MLPs and RNNs only, and leave transformers open.
- Walrus is a space-time transformer that emulates physical fields autoregressively. It relies on exactly the stabilisers that Iqbal's mechanism might make unnecessary: a normalisation at every block input, normalisation of queries and keys, residual connections, layer-scale initialisation and drop-path.
- The experiment: make the processor blocks of a small Walrus U(1)-equivariant, remove the stabilisers, and compare against the same processor with unconstrained weights (the control) and against ordinary Walrus. Data: one dataset from The Well, `planetswe`.
- The questions, kept small:
  - Q1, at initialisation: is there a transition in the weight scale $\sigma_w$ above which the symmetric processor keeps a non-zero signal and the protected phase information all the way through? Where is it for a whole Walrus block?
  - Q2, training: does the symmetric processor without norms or residuals train, where the unconstrained control fails?
  - Q3, rollouts (exploratory): how do errors grow over long autoregressive rollouts for each variant?
- A clean "no" is a valid result. The claim being tested is trainability, not that the symmetric model beats Walrus.

---

## 2. Background: Iqbal et al. 2026

Iqbal, Keller, Song, Miyato and Welling, "Spontaneous symmetry breaking and Goldstone modes for deep information propagation", arXiv:2605.14685.

### 2.1 The layer

- Group the hidden neurons in pairs and read each pair as a complex number $z = x_{2i} + i\, x_{2i+1}$, an arrow in the plane.
- Each hidden layer is
  $$z^{l+1} = W\, \phi(z^l),$$
  with no bias.
- $W$ is built from $2 \times 2$ blocks of the form $\begin{pmatrix} a & -b \\ b & a \end{pmatrix}$. Each block multiplies an arrow by the complex number $a + ib$: it scales and rotates it.
- $\phi$ is a radial tanh. It squashes an arrow's length and keeps its direction:
  $$\phi(z) = \tanh(|z|)\, \frac{z}{|z|}.$$
- Both pieces commute with the global rotation $z \mapsto e^{i\theta} z$ applied to every pair at once. So the whole hidden stack is U(1)-equivariant: rotate every input pair by $\theta$, and every hidden pair at every depth rotates by $\theta$ too.
- The input and output layers are ordinary linear layers with biases. They break the symmetry, and the task (MNIST, Fashion-MNIST) has no rotational symmetry. The symmetry is purely an internal design tool, not a property of the data.

### 2.2 Two phases

- The weights are drawn with standard deviation $\sigma_w / \sqrt{N}$, where $N$ is the number of real input features. With this convention, one layer at small amplitude multiplies the mean squared length $c$ of the arrows by $\sigma_w^2$:
  $$c^{l+1} \approx \sigma_w^2\, c^l \quad \text{for small } c.$$
- Unbroken phase, $\sigma_w < 1$: lengths shrink to zero with depth. All inputs end up at the origin and information is lost.
- Broken phase, $\sigma_w > 1$: small lengths grow, the tanh stops them growing forever, and lengths settle at a non-zero value $c^\star$, the order parameter. The arrows have a length but no preferred direction: the symmetry is spontaneously broken, as in a magnet below its Curie temperature.

### 2.3 The Goldstone mode: why the symmetry helps

- Take two inputs $a$ and $b$ and their hidden representations at layer $l$. Their overlap is the complex number
  $$C = \frac{\sum_i \bar{z}_{a,i}\, z_{b,i}}{\|z_a\|\, \|z_b\|}.$$
- In the broken phase, the phase $\arg C$ is exactly conserved from layer to layer (paper eq. 11). Its magnitude $|C|$ decays, but slowly, over tens of layers (eq. 12).
- The reason: a global rotation costs nothing, because the network is equivariant. So the network cannot restore any particular angle. Differences along that "flat" direction neither grow nor shrink. This is the Goldstone mode.
- The same flat direction carries gradients. For any U(1)-equivariant map $f$, differentiating $f(e^{i\alpha} z) = e^{i\alpha} f(z)$ at $\alpha = 0$ gives
  $$J_f\, (iz) = i\, f(z),$$
  so the Jacobian along the rotation direction is as large as the output itself. It cannot vanish while the signal is non-zero, at any depth. This is the content of the paper's eq. 7.
- A toy version makes it concrete:
  - Scalar network $x \mapsto \tanh(2x)$: inputs 0.5 and 0.8 both go to the fixed point 0.957 (check: $\tanh(2 \times 0.957) = 0.957$). Near it the slope is $2(1 - 0.957^2) \approx 0.17$, so the difference between the two inputs shrinks about 6-fold per layer, and the input is forgotten.
  - Arrow version, with a complex weight (scale 2, any rotation) and radial tanh: the lengths 0.5 and 0.8 both go to 0.957 as before, but a $40^\circ$ angle between two inputs is kept exactly, at every depth.
  - With a generic real $2 \times 2$ matrix instead, angles are pulled towards the matrix's preferred direction and the $40^\circ$ gap dies ($40^\circ \to 25^\circ \to 14^\circ \to 8^\circ \dots$).

### 2.4 What the paper shows, and what it doesn't

- 100-layer MLPs with no LayerNorm, BatchNorm or residuals train, but only for $\sigma_w > 1$. The control (same radial tanh, unconstrained weights) stays near chance.
- Blocks of $k$ neurons with an $O(k)$ symmetry do better, and keep the representation's rank at least $k$.
- U(1) RNNs and GRUs remember for longer. In the U(1) GRU the gates are real functions of the invariant lengths $|h|$.
- A preliminary U(1) convolutional RNN shows long-lived vortices.
- Not covered: transformers. The paper's footnote 3 points out that neurons in a transformer are related by permutation symmetry, and leaves the question open. The transformer adaptation below is our own reasoning, not a published method.

---

## 3. Why Walrus

Walrus: McCabe et al., arXiv:2511.15684. A space-time-factorised transformer that predicts the next frame of a physical field, trained on The Well (arXiv:2412.00568).

- Each processor block has two sub-blocks:
  - a time sub-block: attention along time at each spatial position, with no feed-forward branch;
  - a space sub-block: attention over all spatial tokens, with a feed-forward branch run in parallel on the same input.
- The encoder turns field patches into tokens; the decoder turns tokens back into fields. The model predicts the change $u_{t+1} - u_t$, and a rollout repeats the step many times.
- Stabilisers Walrus uses, which Iqbal's mechanism might replace:
  - `RMSGroupNorm` at the start of every sub-block;
  - LayerNorm on queries and keys, "to improve training stability";
  - residual connections around every sub-block;
  - layer-scale: output projections start about $10^{-6}$ times smaller, so each block starts close to the identity;
  - drop-path.
- Walrus uses symmetry only through the data: rotation and reflection augmentation, and patch jittering (random shifts before tokenising), which greatly improved rollout stability. Iqbal's conclusion contrasts this "data symmetry" use with his "internal symmetry as a tool for propagating information". This experiment tries the second kind inside Walrus.
- Long rollouts are Walrus's weak point. A rollout applies the same learned step again and again, which is loosely like depth. That is the motivation for Q3, with the caveat in §6.6.

---

## 4. The transformer, part by part: what changes and why

The rule we follow: make each sub-block look like Iqbal's layer, $W\, \phi(z)$ with a bias-free U(1) $W$, and keep Walrus's own structure wherever it is already equivariant. Hidden channels are paired $(2i, 2i+1)$; the global rotation turns every pair of every token by the same angle.

All of this is implemented in `walrus/models/u1/` and tested in `u1_experiment/tests/test_u1.py`: every symmetric module and block is equivariant to below $10^{-5}$ relative error, and the copies of the original blocks reproduce them bit for bit when set to the original settings.

### 4.1 Parts that must change

Linear layers (all of them inside the processor):
- Space sub-block: the fused projection that produces the feed-forward input and Q, K, V; the feed-forward output `ff_out`; the attention output `attn_out`. Time sub-block: `input_head` (Q, K, V) and `output_head`, which are $1 \times 1$ convolutions, i.e. linear maps over channels.
- Theory: a real $2 \times 2$ matrix commutes with every rotation exactly when it has the form $\begin{pmatrix} a & -b \\ b & a \end{pmatrix}$ (Schur's lemma for $SO(2)$). So the most general equivariant linear layer is a matrix of such blocks: `U1Linear`.
- Biases must go: a bias $b$ would need $R(\theta)\, b = b$ for every $\theta$, so $b = 0$. All these layers have biases in Walrus except `attn_out`.
- Every split of the channels (fused output into FF, Q, K, V; channels into heads; each head into q, k, v in the time block) must fall on whole pairs. At hidden 512, feed-forward width 768 and 16 heads of 32 channels, all splits are even.
- Expected effect: half the free parameters per layer (an $N \to M$ layer has $NM/2$ instead of $NM$), and no way to prefer any direction in the pair plane.

Block input normalisation (`RMSGroupNorm`):
- Despite its name, the code divides each channel by its own RMS over space. Different channels in a pair get different factors, so a rotated input is not normalised as a rotation of the original. Measured equivariance error: 0.15 to 0.34 depending on the input.
- In the variants without norms (D, E, G) we put the radial tanh $\phi$ at the start of each sub-block instead. Reasons:
  - It makes each sub-block start the way Iqbal's layer does, $W\, \phi(z)$.
  - Without it, the time sub-block and the space attention branch are linear in the values (the softmax weights are positive, bounded and sum to 1). A linear path has nothing to cap the signal, so a stable non-zero length would need the gain to be above 1 at small amplitude and below 1 at large amplitude at the same time. By the estimate in §5.1 that would leave only a narrow window around $0.92 < \sigma_w < 1$, instead of Iqbal's "any $\sigma_w > 1$". The $\phi$ at the input removes this problem.
  - It is a radial relative of DyT (Zhu et al. 2025), which replaces LayerNorm by an element-wise tanh.
- In variant C ("symmetric, with stabilisers") we keep a normalisation but make it equivariant: `U1RMSNorm` divides each pair by its RMS length over space, $z \mapsto g_p\, z / \sqrt{\langle |z|^2 \rangle_{\text{space}} + \epsilon}$, with one learnable scalar $g_p$ per pair and no bias. A scalar per pair commutes with rotation; a per-channel weight would not.

Feed-forward activation (SwiGLU):
- SwiGLU multiplies channels element-wise by gates. Scaling the two components of an arrow by different amounts bends it, so it is not equivariant.
- We replace it by $\phi$ on all feed-forward channels. The feed-forward path becomes $W_2\, \phi(W_1\, \phi(x))$: two of Iqbal's layers in a row. Without SwiGLU's halving, `ff_out` takes all 768 channels instead of 384.
- Possible later ablation: a gate in the style of Iqbal's U(1) GRU, $u \odot \sigma(a\, |g| + b)$, which gates value pairs $u$ by real functions of the invariant lengths $|g|$. It is closer to Walrus's gated feed-forward but does not saturate, so it may not produce the broken-phase fixed point. Not implemented yet.

Query and key normalisation (LayerNorm):
- LayerNorm subtracts the mean over channels, which depends on the arrows' directions, and has a separate weight and bias per channel. Neither is equivariant.
- We replace it by a per-head RMS normalisation with one learnable gain per head, initialised to 1:
  $$q \mapsto s_h\, \sqrt{d}\, \frac{q}{\|q\|}, \qquad \text{and the same for } k.$$
  This is equivariant because rotation does not change $\|q\|$. It is cosine attention with a learned temperature, as in Swin V2.
- Why keep a q/k normalisation at all: its job is to bound the attention logits so that softmax does not collapse onto one token (Dehghani et al. 2023). That is a different failure from signal loss through depth. Removing it would mix two effects in the D-against-G comparison.
- At initialisation it gives the same logit scale as the original (unit RMS per channel, then the usual $1/\sqrt{d}$). A side effect: the attention pattern no longer depends on the overall amplitude of q and k.

Drop-path:
- In a block without a residual, drop-path sets a sample's whole output to zero. With bias-free U(1) layers that zero stays zero all the way to the decoder: the sample is destroyed, not regularised.
- Set to 0 in every variant, including the Walrus baseline A, so the comparison stays fair. This is the one PT9 setting changed for all variants.

Layer-scale:
- Multiplying a layer's weights by a scalar is equivariant, so it is allowed. But without a residual it multiplies the signal by about $10^{-6}$ per block and kills it. So it is on only in the variants with residuals (A, C). The variants without residuals use the $\sigma_w$ initialisation instead.

### 4.2 Parts that are already equivariant and stay as they are

- Attention scores: $q \cdot k$ summed over a head's channels equals $\mathrm{Re}(\bar{q} \cdot k)$ in complex form, which does not change when $q$ and $k$ rotate by the same angle.
- The attention average $\sum_j p_j v_j$: a weighted sum with real weights of rotated arrows is the rotated sum.
- Splitting into heads: fine as long as each head holds whole pairs.
- Rotary position embedding (space): it rotates adjacent channel pairs by position-dependent angles, the same pairing as ours. Rotations in the same plane commute, so it is equivariant. It rotates the first $3/4$ of each head in chunks of `head_dim // 4` channels per axis; pairs stay whole only if `head_dim` is a multiple of 8. With 32 it is 8 channels per axis. This is why the model is H512 with 16 heads and not H416 (which gives `head_dim` 26). Tested directly.
- Relative position bias and causal mask (time): they act on the scores, which are invariant.
- Residual connections: arrow plus arrow is equivariant. Whether to use them is an experimental switch, not a symmetry question.
- The periodic roll of tokens between blocks: a spatial shift, which commutes with rotating channels.

### 4.3 Parts left ordinary on purpose

- Encoder and decoder. They play the role of Iqbal's input and output layers: they turn physical fields into arrows and back, and they break the symmetry. The global angle is therefore not physical; only relative angles carry information.
- Patch jittering stays on in all variants. It is spatial and unrelated to the channel symmetry, and turning it off would confound the comparison.
- Delta prediction and the input/output normalisation of the fields.

### 4.4 Summary of the block, original versus symmetric

- Original space sub-block: $x + \text{LS}\big(W_a\, \mathrm{Attn}(\mathrm{LN}(q), \mathrm{LN}(k), v) + W_f\, \mathrm{SwiGLU}(\cdot)\big)$, all fed from $\mathrm{RMSGroupNorm}(x)$, with biased linear layers.
- Symmetric space sub-block (variant D): $W_a\, \mathrm{Attn}(\mathrm{HeadRMS}(q), \mathrm{HeadRMS}(k), v) + W_f\, \phi(\cdot)$, all fed from $\phi(x)$, with bias-free U(1) layers, no residual, no layer-scale.
- Original time sub-block: $x + \text{LS}\big(W_o\, \mathrm{Attn}_t(\mathrm{LN}(q), \mathrm{LN}(k), v)\big)$, fed from $\mathrm{RMSGroupNorm}(x)$.
- Symmetric time sub-block (D): $W_o\, \mathrm{Attn}_t(\mathrm{HeadRMS}(q), \mathrm{HeadRMS}(k), v)$, fed from $\phi(x)$.

---

## 5. What might go wrong (theory)

### 5.1 Averaging shortens arrows, so the transition may not be at $\sigma_w = 1$

- Attention averages value arrows across tokens. Arrows pointing different ways partly cancel, which pulls lengths back towards zero, towards the unbroken phase.
- Let $\alpha$ be the fraction of value power that survives the attention average: 1 if all attended tokens agree, less if they differ. A rough estimate, linearised at small amplitude ($\phi(z) \approx z$) and treating branches as independent:
  - time sub-block gain: two linear layers and one average, $\sigma_w^4\, \alpha_t$;
  - space sub-block gain: feed-forward (two layers, no average) plus attention (two layers and one average), summed, $\sigma_w^4\, (1 + \alpha_s)$;
  - whole block: $\sigma_w^8\, \alpha_t\, (1 + \alpha_s)$, which equals 1 at
  $$\sigma_c = \big[\alpha_t\, (1 + \alpha_s)\big]^{-1/8}.$$
  - Examples: $\alpha_t = \alpha_s = 1$ gives $2^{-1/8} = 0.92$; $\alpha_t = 1, \alpha_s = 0$ gives 1.0; $\alpha_t = \alpha_s = 0.25$ gives $(0.3125)^{-1/8} = 1.16$.
- The init diagnostics measure $\alpha_t$ and $\alpha_s$ directly and locate the transition by sweeping $\sigma_w$.

### 5.2 Rank collapse among tokens

- The protected phase is one global angle per sample. It helps tell inputs apart, not tokens within an input.
- Pure attention makes tokens alike exponentially fast with depth (Dong et al. 2021; Noci et al. 2022). Nothing in the symmetry obviously prevents this. The parallel feed-forward branch, which acts per token, should slow it.
- First sign: in the tiny CPU test of the diagnostics, token similarity in D and G rose from 0.41 to 0.90–0.99 over 3 blocks. To be checked at full size.

### 5.3 Other risks

- Lengths get pinned: in the broken phase all lengths settle near one value, so amplitudes must be carried by relative phases and by which channels are active, not by lengths.
- Errors persist too: along the flat direction errors neither grow nor shrink. That might mean slow drift instead of blow-up, but also no self-correction.
- Fewer parameters at equal width. Per block at hidden 512, feed-forward 768, 16 heads (printed by the tests):
  - original (A): 2,693,632;
  - symmetric (D): 1,442,368. Space: fused $512 \to 2304$ gives $512 \times 2304 / 2 = 589{,}824$, `ff_out` $768 \times 512 / 2 = 196{,}608$, `attn_out` $512 \times 512 / 2 = 131{,}072$, q/k gains 32. Time: $512 \times 1536 / 2 = 393{,}216$, $512 \times 512 / 2 = 131{,}072$, q/k gains 32, relative-position table 512. Total $917{,}536 + 524{,}832 = 1{,}442{,}368$;
  - generic control (G): 2,884,160, i.e. twice D's weights plus the same 576 gains and bias table.
  - So 6 blocks are about 16.2 M (A), 8.7 M (D) and 17.3 M (G). G has twice D's parameters; any result must keep this in mind.
- Depth: 6 blocks is about 24 linear layers in a row, against Iqbal's 100. The D-against-G difference may be small at this depth. Deeper D and G runs are the follow-up if so.
- Walrus is not recurrent in latent space: each rollout step re-encodes the predicted field. The symmetric processor acts within a step (depth), not across steps. So Q3 can only show indirect effects.

---

## 6. The experiment

### 6.1 Variants

All share the encoder, decoder, data, PT9 training settings and seed handling; drop-path is 0 in all.

| ID | Weights | Block input | Feed-forward | Q/K norm | Residual | Role |
| --- | --- | --- | --- | --- | --- | --- |
| A | original | `RMSGroupNorm` | SwiGLU | LayerNorm | yes, with layer-scale | Walrus baseline |
| B | original | none | SwiGLU | LayerNorm | no | plain control without stabilisers |
| C | U(1) | `U1RMSNorm` | $\phi$ | head RMS | yes, with layer-scale | symmetric with stabilisers |
| D | U(1) | $\phi$ | $\phi$ | head RMS | no | the key test |
| G | generic, bias-free | $\phi$ | $\phi$ | head RMS | no | control for D: only the weight constraint differs |
| E (optional) | U(1) | $\phi$ | $\phi$ | head RMS | yes | separates symmetry from residuals |
| G2 (optional) | generic, bias-free | element-wise tanh | element-wise tanh | head RMS | no | generic weights and generic nonlinearity |

- D against G is the main comparison, as in Iqbal's Fig. 3. G keeps the radial tanh, like Iqbal's control, so the only difference is the constraint on the weights.
- B differs from D in many ways at once, so a D-versus-B gap alone cannot be credited to the symmetry.

### 6.2 Model and data

- Model: hidden 512, 6 processor blocks, feed-forward 768, 16 heads (`head_dim` 32). A nudge from the smallest shape of the user's grid runs (H416/L6/M768), needed for the RoPE pairing rule.
- Data: `planetswe` (rotating shallow water on a sphere, $256 \times 512$, 40 trajectories of 3,024 steps). Chosen for its rollout stability and long trajectories. Train on the train split, compare on the validation split.
- Training: the PT9 substrate settings on one P100 (batch 2, 4 accumulation steps, Adam at $2 \times 10^{-4}$, 6 input steps), fp32.

### 6.3 Diagnostics at initialisation (Q1)

Before any training, for D and G over 8 values of $\sigma_w$ from 0.5 to 5 (and A once), on one real batch, per block:
- the order parameter (mean pair length);
- token similarity (1 means rank collapse);
- $|C|$ between different samples;
- $|C|$ and $\arg C$ between a sample and the same sample with its processor input rotated by 1 rad. For an equivariant processor this must be exactly $|C| = 1$, $\arg C = 1$ at every block. It is the direct check that the protected phase survives;
- attention entropy per head, and $\alpha$;
- gradient norm per block after one backward pass.

The CPU test on a tiny model already shows the expected split: D keeps $|C| = 1.000$ and $\arg C = 1.000$ at every block, G drops to 0.5–0.75 with $\arg C$ near 0.

### 6.4 Training (Q2)

- Fast path, agreed with the user: short runs of A, D and G in parallel (a few hours each, one GPU each), then decide on full-length runs and on B and C.
- $\sigma_w$ for D from the diagnostics. G is trained at D's value and at its own best value by the same rule, fixed before seeing any training result.
- A variant "trains" only if it clearly beats persistence ($u_{t+1} = u_t$), with the margin fixed before looking.

### 6.5 Rollouts (Q3, exploratory)

- Rollout error against step on the validation trajectories, over several hundred steps for the checkpoints that matter.
- Longitude energy spectra (does the field blur or blow up?) and a phase-drift measure for moving structures.

### 6.6 Caveats

- Iqbal's evidence covers MLPs and RNNs on small benchmarks; the transformer adaptation is ours.
- Walrus's hyper-parameters were tuned for the standard architecture. If a variant fails, try a small learning-rate sweep before concluding.
- One P100 for a few hours is far less training than the PT9 runs; rollout quality may reflect undertraining rather than architecture.
- The validation set is small: report spread across trajectories, not just means.

---

## 7. Status on 2026-12-06

- Done: environment and data on Ulysses; U(1) blocks, configs and 23 unit tests (commit `5b67fad`); init diagnostics and plotting, tested on CPU (commit `5cf4ca7`).
- Waiting: the `planetswe` download.
- Next: a timing run at full size, the diagnostics on `planetswe`, then the proposal for short A, D and G training runs.

---

## 8. References

- Iqbal, Keller, Song, Miyato, Welling 2026, "Spontaneous symmetry breaking and Goldstone modes for deep information propagation", arXiv:2605.14685.
- McCabe et al. 2025, "Walrus", arXiv:2511.15684.
- Ohana et al. 2024, "The Well", arXiv:2412.00568.
- Schoenholz et al. 2017, "Deep Information Propagation", arXiv:1611.01232.
- Dong, Cordonnier, Loukas 2021, "Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially with Depth", arXiv:2103.03404.
- Noci et al. 2022, "Signal Propagation in Transformers: Theoretical Perspectives and the Role of Rank Collapse", arXiv:2206.03126.
- Dehghani et al. 2023, "Scaling Vision Transformers to 22 Billion Parameters", arXiv:2302.05442.
- Liu et al. 2022, "Swin Transformer V2", arXiv:2111.09883.
- He et al. 2023, "Deep Transformers without Shortcuts", arXiv:2302.10322.
- Zhu et al. 2025, "Transformers without Normalization", arXiv:2503.10622.
