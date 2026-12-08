# A U(1)-symmetric processor for Walrus: aims, theory, variants and strategy

Working summary, written 2026-12-06, updated 2026-12-08. Numbers and their sources are in `RESULTS.md`, the day-by-day record in `LOG.md`, a plainer walkthrough in `EXPLAINED.md`, the longer design notes in `OVERVIEW.md`, and charts of the short runs in `notebooks/short_runs_train_more.ipynb` (kernel `walrus_u1`).

Contents:
1. What we are doing and why
2. Background: Iqbal et al. (2026)
3. Walrus
4. Making the processor U(1)-equivariant, part by part
5. Where the transition should sit
6. The variants
7. Risks
8. Strategy
9. Results so far
10. References

---

## 1. What we are doing and why

- Deep networks lose information with depth unless something holds the signal up. Transformers rely on several stabilisers for this: normalisation layers, residual connections, layer-scale, and a normalisation on queries and keys.
- Iqbal et al. propose a different mechanism:
  - make the hidden layers equivariant under a continuous symmetry;
  - initialise them in the phase where that symmetry is spontaneously broken;
  - then a Goldstone mode carries both signal and gradients through depth.
- Their evidence is for MLPs, RNNs and GRUs. Their footnote 3 notes that transformers are not covered. Whether the mechanism survives attention, which averages over tokens, is the open question.
- Walrus (McCabe et al., 2025) is a good test bed:
  - a factorised space–time transformer trained on The Well;
  - a clear stabiliser stack to remove;
  - a known weakness, long rollouts, where better information propagation might help.

The questions, in order of priority:
- Q1, initialisation:
  - Does the U(1) processor show an order–disorder transition in the weight scale $\sigma_w$?
  - Is the relative phase between two runs that differ by a global rotation exactly preserved through all blocks?
  - Do gradients reach the first block?
- Q2, training: does the U(1) processor without norms or residuals (variant D) train, i.e. clearly beat the persistence baseline? Does it beat the same processor with unconstrained weights (variant G)?
- Q3, rollouts (exploratory): over 60 or more autoregressive steps, does D's error grow differently from G's and from Walrus's?

---

## 2. Background: Iqbal et al. (2026)

### 2.1 The layer

Group the $2n$ hidden neurons into $n$ pairs and read each pair as a complex number:

$$z_k = x_{2k} + i\,x_{2k+1}, \qquad z \in \mathbb{C}^n .$$

A hidden layer is

$$z^{l+1} = W\,\phi(z^l), \qquad W \in \mathbb{C}^{m\times n}, \qquad \phi(z)_k = \tanh(|z_k|)\,\frac{z_k}{|z_k|},$$

with no bias.

- In real form, each complex entry $w = a + ib$ of $W$ is the $2\times 2$ block
  $$\begin{pmatrix} a & -b \\ b & a \end{pmatrix},$$
  which scales a pair by $|w|$ and rotates it by $\arg w$.
- The radial tanh $\phi$ squashes each pair's length and keeps its direction.
- The global U(1) action rotates every pair by the same angle, $z \mapsto e^{i\theta} z$. Both pieces commute with it:
  $$W\big(e^{i\theta}z\big) = e^{i\theta}\,Wz, \qquad \phi\big(e^{i\theta}z\big) = e^{i\theta}\,\phi(z).$$
  So the whole hidden stack is equivariant: rotating the input pairs rotates every hidden layer by the same angle.
- The input and output layers are ordinary affine maps and break the symmetry. The data need not have any rotational symmetry. The symmetry is an internal design tool.

### 2.2 Why these are the only equivariant pieces

Schur's lemma for SO(2): a real $2\times 2$ matrix $M$ commutes with every rotation $R(\theta)$ if and only if

$$M = aI + bJ, \qquad J = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}.$$

- Proof: $R(\theta) = \cos\theta\, I + \sin\theta\, J$, so commuting with every $R(\theta)$ is the same as commuting with $J$.
- Write $M = \begin{pmatrix} p & q \\ r & s \end{pmatrix}$. The condition $MJ = JM$ gives $s = p$ and $r = -q$, i.e. $M = pI - qJ$.

Consequences:
- A real linear map between paired spaces is equivariant if and only if every $2\times2$ block has this form, i.e. it is complex-linear.
  - It has half the free parameters of a general real map of the same shape: $NM/2$ instead of $NM$ for an $N \to M$ layer.
- A bias $b$ would need $R(\theta)\,b = b$ for all $\theta$, which forces $b = 0$. So equivariant layers are bias-free.
- An equivariant pointwise nonlinearity on one pair that keeps directions has the form $f(z) = g(|z|)\,z$ with $g$ real. The radial tanh is $g(r) = \tanh(r)/r$.

### 2.3 Mean-field theory and the two phases

- Initialise the real weights with standard deviation $\sigma_w/\sqrt{N}$, where $N = 2n$ is the number of real inputs. A complex entry then has
  $$\mathbb{E}|w|^2 = \frac{2\sigma_w^2}{2n} = \frac{\sigma_w^2}{n}.$$
- For wide layers the pre-activations are circular complex Gaussian. The mean squared pair length $c^l = \mathbb{E}|z_k^l|^2$ obeys
  $$c^{l+1} = \sigma_w^2\, \mathbb{E}_{z \sim \mathcal{CN}(0,\, c^l)}\big[\tanh^2|z|\big].$$
- At small amplitude $\tanh^2 r \approx r^2$, so
  $$c^{l+1} \approx \sigma_w^2\, c^l .$$

This gives two phases:
- Unbroken phase, $\sigma_w < 1$: $c^l \to 0$ geometrically. All inputs collapse to the origin and the network forgets.
- Broken phase, $\sigma_w > 1$:
  - small lengths grow, the tanh caps them, and $c^l \to c^\star > 0$, the fixed point of the recursion;
  - pairs have a typical length but no preferred direction, so the symmetry is spontaneously broken;
  - the order parameter is the typical length, $\langle |z| \rangle$ or $\sqrt{c^\star}$.

### 2.4 The Goldstone mode

For two inputs $a$, $b$, define the complex overlap at layer $l$:

$$C^l = \frac{\sum_k \overline{z_{a,k}^l}\, z_{b,k}^l}{\|z_a^l\|\,\|z_b^l\|}, \qquad |C^l| \le 1 .$$

Phase conservation (paper eq. 11): in the mean-field limit, $\arg C^{l+1} = \arg C^l$.
- Sketch:
  - Write $C^l = |C^l|\,e^{i\psi}$. If $(z_a, z_b)$ is circular complex Gaussian with correlation $C^l$, then $(z_a, e^{-i\psi} z_b)$ has real, non-negative correlation $|C^l|$.
  - By equivariance of $\phi$,
    $$\mathbb{E}\big[\overline{\phi(z_a)}\,\phi(z_b)\big] = e^{i\psi}\,\mathbb{E}\big[\overline{\phi(z_a)}\,\phi(e^{-i\psi} z_b)\big].$$
  - The last expectation is real, because the joint law of $(z_a, e^{-i\psi}z_b)$ is invariant under complex conjugation, and it is non-negative. Hence $C^{l+1} \propto e^{i\psi}$.
- The magnitude $|C^l|$ still decays towards a fixed point, but slowly in the broken phase (paper eq. 12).

Why this protects information:
- A global rotation costs nothing, because the network is equivariant. So no layer can prefer an angle.
- Differences along the rotation direction therefore neither grow nor shrink. That flat direction is the Goldstone mode.

Why it protects gradients:
- For any U(1)-equivariant map $f$, differentiate $f(e^{i\alpha}z) = e^{i\alpha} f(z)$ at $\alpha = 0$:
  $$J_f(z)\,(iz) = i\,f(z).$$
- The Jacobian along the rotation direction $iz$ has the same size as the output. It cannot vanish while the signal $f(z)$ is non-zero, at any depth.
- Composing layers preserves this: each layer maps the rotation direction of its input to the rotation direction of its output.

A toy example:
- Scalar net $x \mapsto \tanh(2x)$:
  - the inputs 0.5 and 0.8 both converge to the fixed point $x^\star = 0.957$ (check: $\tanh(2 \times 0.957) = 0.957$);
  - the slope there is $2(1 - 0.957^2) \approx 0.17$, so their difference shrinks about 6-fold per layer and the input is forgotten.
- Pair version, $z \mapsto 2e^{i\beta}\,\phi(z)$: lengths 0.5 and 0.8 both converge to 0.957 as before, but an angle of $40^\circ$ between two inputs is kept exactly at every depth.
- A generic real $2\times2$ weight instead of a complex one pulls directions towards its dominant eigenvector, and the $40^\circ$ gap decays: $40^\circ \to 25^\circ \to 14^\circ \to 8^\circ \to \cdots$.

### 2.5 What the paper shows

- 100-layer U(1) MLPs train without any normalisation or residual connection, but only for $\sigma_w > 1$.
- The control (same radial tanh, unconstrained real weights) stays near chance.
- $O(k)$ blocks do better still, and keep the representation rank at least $k$.
- U(1) RNNs and GRUs remember longer.
- Not covered: attention and transformers.

---

## 3. Walrus

- Walrus encodes field patches into tokens, applies a stack of processor blocks, and decodes back to fields.
- It predicts the increment $u_{t+1} - u_t$. A rollout repeats the step.
- Each processor block is a time sub-block followed by a space sub-block.

Notation:
- $x$: the token states;
- $\mathrm{N}$: the block-input normalisation, `RMSGroupNorm`;
- $\mathrm{LN}$: the LayerNorm on queries and keys;
- $\mathrm{LS}$: layer-scale, with output weights initialised about $10^{-6}$ times smaller.

Time sub-block, with $(q,k,v) = W_{qkv}\,\mathrm{N}(x)$:

$$x \;\leftarrow\; x + \mathrm{LS}\Big(W_o\,\mathrm{Attn}_t\big(\mathrm{LN}(q), \mathrm{LN}(k), v\big)\Big).$$

Space sub-block, with $(h,q,k,v) = W_{\text{fused}}\,\mathrm{N}(x)$:

$$x \;\leftarrow\; x + \mathrm{LS}\Big(W_a\,\mathrm{Attn}_s\big(\mathrm{LN}(q), \mathrm{LN}(k), v\big) + W_f\,\mathrm{SwiGLU}(h)\Big).$$

- $\mathrm{Attn}_t$ attends along time at each position, with a relative-position bias and a causal mask. It has no feed-forward branch.
- $\mathrm{Attn}_s$ attends over all spatial tokens, with rotary position embedding (RoPE). Its feed-forward branch runs in parallel on the same input.
- The linear layers have biases, except $W_a$.
- Drop-path randomly zeroes branches during training.

---

## 4. Making the processor U(1)-equivariant, part by part

The rule:
- Make each sub-block look like Iqbal's layer, $W\,\phi(z)$ with bias-free complex $W$.
- Keep Walrus's own structure wherever it is already equivariant.
- Channels are paired $(2k, 2k+1)$. The global rotation turns every pair of every token by the same angle.
- The encoder and decoder stay ordinary. They play the role of Iqbal's symmetry-breaking input and output layers.

### 4.1 Parts that are already equivariant

- Attention scores. For one head with paired channels,
  $$q\cdot k = \sum_j \big(q_{2j}k_{2j} + q_{2j+1}k_{2j+1}\big) = \mathrm{Re}\Big(\sum_j \overline{q_j}\,k_j\Big),$$
  which is unchanged when $q$ and $k$ are both multiplied by $e^{i\theta}$. So the softmax weights $p_{ij}$ are invariant.
- The attention average. With real weights $p_{ij}$,
  $$\sum_j p_{ij}\, e^{i\theta} v_j = e^{i\theta} \sum_j p_{ij}\, v_j .$$
- RoPE.
  - It rotates each adjacent channel pair by a position-dependent angle $\omega p$. Rotations of the same plane commute, so RoPE commutes with the global rotation, provided its pairs coincide with ours.
  - Walrus rotates chunks of `head_dim`/4 channels per spatial axis, so pairs stay whole when `head_dim` is a multiple of 8. We use 16 heads of 32 channels at hidden size 512.
- The relative-position bias and the causal mask act on the invariant scores.
- Splitting channels into heads, or into $h, q, k, v$, is equivariant as long as every split falls between pairs.
- Residual connections: $x + F(x)$ is equivariant when $F$ is. Whether to use them is an experimental switch, not a symmetry question.
- Layer-scale: multiplying by a real scalar is equivariant.
- The periodic spatial roll of tokens between blocks acts on positions, not channels.

### 4.2 Parts that break the symmetry, and their replacements

Linear layers:
- All processor linear layers become bias-free complex-linear maps (`U1Linear`):
  - $W_{\text{fused}}$, $W_a$ and $W_f$ in space;
  - $W_{qkv}$ and $W_o$ in time, which are $1\times1$ convolutions.
- They are initialised with real standard deviation $\sigma_w/\sqrt{N_{\text{in}}}$.

Block-input normalisation:
- `RMSGroupNorm` divides each channel $c$ by its own RMS over space,
  $$x_c \mapsto \gamma_c\, \frac{x_c}{\mathrm{rms}_c(x)}.$$
  The two halves of a pair get different factors, so a rotated input is not normalised as a rotated output.
- In the variants without norms it is replaced by the radial tanh $\phi$ at the start of each sub-block.
  - This makes each sub-block start like Iqbal's layer, $W\,\phi(z)$.
  - Without it the time sub-block would be linear in the values, with nothing to cap the signal (§5).
- In the symmetric variant with stabilisers it is replaced by `U1RMSNorm`. This rescales each pair by its RMS length over space, with one scalar gain per pair:
  $$z_p \;\mapsto\; g_p\,\frac{z_p}{\sqrt{\langle |z_p|^2\rangle_{\text{space}} + \epsilon}}, \qquad g_p \in \mathbb{R} .$$

Feed-forward activation:
- SwiGLU multiplies channels element-wise by gates. Scaling the two halves of a pair differently bends it.
- It is replaced by $\phi$ on all 768 feed-forward channels. The feed-forward path becomes $W_f\,\phi(h)$ with $h = W\phi(x)$: two of Iqbal's layers in a row.

Query and key normalisation:
- LayerNorm subtracts a channel mean and has per-channel weights and biases. Neither is equivariant.
- It is replaced by a per-head RMS normalisation, with one learnable gain per head:
  $$q \;\mapsto\; s_h\,\sqrt{d}\,\frac{q}{\|q\|}, \qquad k \;\mapsto\; s_h'\,\sqrt{d}\,\frac{k}{\|k\|}.$$
  This is equivariant because $\|e^{i\theta}q\| = \|q\|$.
- Why keep a q/k normalisation at all:
  - its job is to bound the attention logits so that the softmax does not collapse onto one token;
  - that is a different failure from signal loss through depth, so removing it would mix two effects.

Drop-path:
- In a block without a residual, dropping the branch zeroes the sample. With bias-free layers that zero propagates all the way to the decoder.
- It is set to 0 in every variant, including the Walrus baseline, so the comparison stays fair.

Layer-scale:
- It is allowed by the symmetry. But without a residual it multiplies the signal by about $10^{-6}$ per block.
- So it is used only where there is a residual.

### 4.3 The symmetric blocks

These are the blocks of variant D: $\phi$ at the block input, no residual, no layer-scale. $\mathrm{HR}$ is the per-head RMS normalisation, and every $W$ is bias-free and complex-linear.

Time sub-block, with $(q,k,v) = W_{qkv}\,\phi(x)$:

$$x \;\leftarrow\; W_o\,\mathrm{Attn}_t\big(\mathrm{HR}(q), \mathrm{HR}(k), v\big).$$

Space sub-block, with $(h,q,k,v) = W_{\text{fused}}\,\phi(x)$:

$$x \;\leftarrow\; W_a\,\mathrm{Attn}_s\big(\mathrm{HR}(q), \mathrm{HR}(k), v\big) + W_f\,\phi(h).$$

---

## 5. Where the transition should sit

- Attention averages value pairs over tokens. Pairs pointing different ways partly cancel, which shortens them and pushes the network towards the unbroken phase.
- Let $\alpha$ be the fraction of value power that survives the average:
  $$\alpha = \frac{\sum_i \big|\sum_j p_{ij}\, v_j\big|^2}{\sum_i \sum_j p_{ij}\,|v_j|^2} \in [0, 1].$$
  It is 1 when all attended tokens agree, and less when they differ.
- Linearise at small amplitude ($\phi(z) \approx z$), treat branches as independent, and count how many times each path is multiplied by $\sigma_w^2$:
  - time sub-block: two linear layers and one average, gain $\sigma_w^4\,\alpha_t$;
  - space sub-block: feed-forward (two layers, no average) plus attention (two layers, one average), summed, gain $\sigma_w^4\,(1 + \alpha_s)$;
  - whole block: $\sigma_w^8\,\alpha_t\,(1+\alpha_s)$.
- The transition is where the block gain is 1:
  $$\sigma_c = \big[\alpha_t\,(1 + \alpha_s)\big]^{-1/8}.$$
- Examples:
  - $\alpha_t = \alpha_s = 1$ gives $2^{-1/8} = 0.92$;
  - $\alpha_t = 1$, $\alpha_s = 0$ gives 1;
  - $\alpha_t = \alpha_s = 0.25$ gives $0.3125^{-1/8} = 1.16$.
- Why $\phi$ goes at the block input:
  - without it, the attention path would be linear end to end;
  - a stable non-zero length would then need a gain above 1 at small amplitude and below 1 at large amplitude at the same time, which leaves only a narrow window of $\sigma_w$;
  - putting $\phi$ first removes this.

---

## 6. The variants

### 6.1 Six switches

Each variant is a setting of six switches, applied to both sub-blocks (`walrus/models/u1/variants.py`):
- "Walrus" weights are the original biased real layers;
- "U(1)" weights are complex-linear and bias-free;
- "generic" weights are real, bias-free and unconstrained, initialised with the same $\sigma_w$.

| Variant | Weights | Block input | FF activation | q/k norm | Residual | Layer-scale | Equivariant |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | Walrus | RMSGroupNorm | SwiGLU | LayerNorm | yes | yes | no |
| B | Walrus | none | SwiGLU | LayerNorm | no | no | no |
| C | U(1) | U1RMSNorm | radial tanh | head RMS | yes | yes | yes |
| D | U(1) | radial tanh | radial tanh | head RMS | no | no | yes |
| E | U(1) | radial tanh | radial tanh | head RMS | yes | no | yes |
| G | generic | radial tanh | radial tanh | head RMS | no | no | no |
| G2 | generic | element-wise tanh | element-wise tanh | head RMS | no | no | no |

### 6.2 What each variant is for

- A, Walrus unchanged (drop-path 0).
  - The reference for what this model can reach on this data.
  - A unit test copies weights from Walrus's own classes and checks that the outputs are bit-identical.
- B, Walrus with its stabilisers removed.
  - Asks whether a deep network without norms and residuals trains here at all.
  - If B trained as well as D, D's success would not be due to the symmetry.
- C, Walrus made symmetric while keeping its stabilisers: an equivariant norm, a residual and layer-scale.
  - Initialised at PyTorch's default scale, $\sigma_w = 1/\sqrt{3}$.
  - Asks what the symmetry constraint costs in a normal, safe architecture.
- D, Iqbal's construction inside a transformer: U(1) weights, radial tanh, nothing else.
  - The main test: can the symmetry alone carry signal and gradients through depth well enough to train?
- G, D's control.
  - Identical except that the weights are unconstrained, so $\phi$ no longer protects anything.
  - If D trains and G does not, the symmetry made the difference.
- E, D plus a residual (no layer-scale).
  - Tests token collapse (§7): the residual keeps passing each token's own state forward.
- G2, fully generic: G with element-wise tanh.
  - The closest thing to an ordinary un-normalised tanh network.
  - Optional; it matters only if G does surprisingly well.

The comparisons that carry the argument:
- D against G: does the symmetry help? This is the headline.
- D against E: is token collapse what limits D?
- D against B: is it the symmetry, or does this data simply tolerate depth without stabilisers?
- C against A: what does the constraint cost when the stabilisers are kept?
- D or E against A: how far is the symmetric network from real Walrus?

### 6.3 Parameter counts

Per block at hidden size 512, feed-forward width 768 and 16 heads of 32 channels, the real weight matrices have:

| Layer | Shape | Entries |
| --- | --- | --- |
| space, fused $h, q, k, v$ | $512 \to 3\cdot 512 + 768 = 2304$ | 1,179,648 |
| space, attention output $W_a$ | $512 \to 512$ | 262,144 |
| space, feed-forward output $W_f$ | $768 \to 512$ | 393,216 |
| time, $q, k, v$ | $512 \to 1536$ | 786,432 |
| time, output $W_o$ | $512 \to 512$ | 262,144 |
| total | | 2,883,584 |

- G uses all of these. D has half: $2{,}883{,}584 / 2 = 1{,}441{,}792$.
- Both variants also have 576 small parameters:
  - the q and k gains, $16 \times 2$ per sub-block, so 64 in total;
  - the time block's relative-position table, 512.
- Per block:
  $$\text{D} = 1{,}441{,}792 + 576 = 1{,}442{,}368, \qquad \text{G} = 2{,}883{,}584 + 576 = 2{,}884{,}160.$$
- Over 6 blocks, the processor parameters are D 8,654,208, G 17,304,960 and A 16,161,792. The encoder and decoder (47,219,972) are shared by all variants.
- Why we compare D and G at the same width:
  - they have identical shapes and compute, because D builds its dense matrix from $a, b$ before multiplying; both take 0.88 s per micro-batch;
  - so the only difference is the constraint;
  - the cost is that G has twice D's parameters, which favours G.
- A parameter-matched G would need width about $512/\sqrt{2} \approx 362$. That would change the token width, the head size and the compute.

---

## 7. Risks

- Averaging shortens pairs (§5), so the transition need not be at $\sigma_w = 1$. This is measured directly.
- Token collapse.
  - The protected direction is one global angle per sample. It separates whole inputs, not tokens within an input.
  - Repeated attention makes tokens alike exponentially fast (Dong et al. 2021), and nothing in the symmetry prevents it.
  - The parallel feed-forward branch, which acts per token, should slow it. The residual in E should stop it.
- In the broken phase, lengths get pinned near $\sqrt{c^\star}$. Amplitude information must then live in relative phases and in which pairs are active.
- Errors along the flat direction neither grow nor shrink. In rollouts that may mean slow drift rather than blow-up, but also no self-correction.
- Depth.
  - Six blocks are about 24 linear layers in a row, against Iqbal's 100.
  - The D–G gap may be small at this depth. Deeper runs are the follow-up.
- Walrus re-encodes each predicted frame. So the symmetric processor acts within a step (depth), not across steps, and its effects on rollouts can only be indirect.

---

## 8. Strategy

### 8.1 Set-up

- Data: `planetswe` from The Well, shallow water on the sphere.
  - Grid: $256 \times 512$, latitude by longitude.
  - Fields: height and velocity $(u_\theta, u_\phi)$.
  - 40 initial conditions $\times$ 3 files of 1,008 steps; training uses IC00–31, validation IC32–35.
- Model: hidden size 512, 6 processor blocks, feed-forward width 768, 16 heads.
- Training: Walrus's PT9 substrate settings.
  - Batch 2, gradient accumulation 4.
  - 6 input frames, time stride 1–5.
  - 2,000 micro-batches per epoch.
  - Adam at $2\times10^{-4}$ with an inverse-square-root schedule.
  - One P100 per run on SISSA's Ulysses.
- Fast path:
  1. code and unit tests;
  2. timing;
  3. initialisation diagnostics;
  4. short A, D and G runs in parallel;
  5. then decide on longer runs and on B, C and E.

### 8.2 Q1: initialisation diagnostics

- One training batch through the untrained model.
- $\sigma_w$ grid: 0.5, 0.69, 0.96, 1.33, 1.85, 2.6, 3.6, 5.
- Recorded per block:
  - the order parameter, $\langle |z| \rangle$ over pairs, tokens and frames;
  - the two-sample overlap $|C|$ between the two samples of the batch (§2.4);
  - the rotated overlap: run the batch again with every pair entering the processor rotated by $\theta = 1$ rad, and compare with the plain run. Exact equivariance predicts $|C| = 1$ and $\arg C = 1$ at every block;
  - token similarity: the mean cosine similarity between different spatial tokens;
  - attention entropy per head, normalised by $\log(\text{number of keys})$, and the averaging fractions $\alpha_t$, $\alpha_s$;
  - the gradient norm per block.
- Rule for choosing $\sigma_w$, fixed before training:
  - take the first grid value clearly in the broken phase, with flat gradients and samples still distinguishable;
  - G gets the same value.

### 8.3 Q2: short training runs

- A, D and G for 6 epochs each.
- Warm-up and cool-down are shortened to one epoch each (500 optimiser steps), so the runs reach the full learning rate.
- What actually happened to the learning rate (found afterwards, §9.3): it reached the peak, but then collapsed within one epoch, so epochs 2–6 trained at 3–7% of it.
- Recorded: training loss, one-step validation VRMSE, NaN or Inf events, and step time.
- For a field $u$ with prediction $\hat u$,
  $$\mathrm{VRMSE} = \sqrt{\frac{\langle (\hat u - u)^2 \rangle_{\text{space}}}{\mathrm{Var}_{\text{space}}(u) + 10^{-7}}},$$
  averaged over fields and samples.
- Reference floor: persistence, $\hat u_{t+1} = u_t$, which is what a zero-increment model predicts.
- A variant "trains" if its one-step VRMSE is at most half of persistence's. This margin was set after seeing the first results (`RESULTS.md` §3), but the conclusion holds for any line between about 0.4 and 1.

### 8.4 Q3: rollouts (exploratory)

- Walrus's rollout validation:
  - 65 autoregressive steps from $t = 6$ (`max_rollout_steps` 60 plus the 5 extra context steps Walrus adds for a causal model), one trajectory per validation file;
  - VRMSE by step, against the persistence rollout $\hat u_{t_0 + k} = u_{t_0}$.
- Done since (§9.4):
  - 505-step rollouts from the epoch-6 checkpoints, with per-trajectory, per-step and per-field VRMSE (`diagnostics/rollout_analysis.py`);
  - the count of unstable rollouts ($\mathrm{VRMSE} \ge 1$);
  - videos of the long rollouts (`diagnostics/make_long_videos.py`).
- Still to do:
  - spectra along longitude, to measure blurring;
  - phase and amplitude errors per wavenumber;
  - the order parameter during the rollout.

### 8.5 Longer training (running)

- A, D and G for 40 epochs (`train_long.sh`), started 2026-12-07.
- Same as §8.3 except the learning-rate schedule, checkpointing and logging, which now follow the PT9 runs:
  - the schedule steps once per epoch, with 10 warm-up and 10 cool-down epochs;
  - checkpoints every 5 epochs;
  - one-step validation every 2 epochs, capped rollout validation (65 steps) every 5;
  - no videos during training; gradient norms logged.
- Over 40 epochs, the learning rate as a fraction of the peak (computed with the scheduler class) is 0.10 at epoch 1, 1.00 at epoch 11, 0.82 at 16, 0.55 at 30, 0.16 at 36 and 0.05 at 40. Its mean over the run is 0.55.
- `drop_path` stays at 0 for all variants (PT9 uses 0.05).
- At the end: chosen checkpoints rolled out for about 200 steps with videos on (`eval_rollout.sh`).

---

## 9. Results so far

### 9.1 Q1

- There is a transition, with $0.69 < \sigma_c < 0.96$. The last-block order parameter is:
  - $3\times10^{-4}$ at $\sigma_w = 0.69$;
  - 0.33 at 0.96, steady from block 2 to block 6;
  - 1.53 at 1.33.
- The estimate agrees. The measured averaging fractions are $\alpha_t \approx 0.99$–$1.00$ and $\alpha_s = 0.37$ (block 1) to $0.97$ (block 6). The formula of §5 then gives
  $$1.37^{-1/8} = 0.96 \quad\text{to}\quad 1.97^{-1/8} = 0.92,$$
  inside the measured interval.
- The protected direction survives exactly in D: the rotated run gives $|C| = 1.000$ and $\arg C = 1.000$ at every block and every $\sigma_w$.
- In G it does not: $|C|$ falls to about 0.5 after one block, and to 0.07–0.48 by block 6.
- Gradients reach block 1 without norms or residuals above the transition. D at $\sigma_w = 1.33$ has $2.8\times10^{-3}$ at block 1 and $1.8\times10^{-3}$ at block 6. Below the transition they vanish.
- Token collapse is real at initialisation: token similarity rises from 0.35 at the processor input to 0.97–1.00 at block 6 in both D and G. A stays at 0.35, because its blocks start near the identity.
- Chosen: $\sigma_w = 1.33$ for D and G.

### 9.2 Q2 and first rollouts (6 epochs, final)

One-step validation VRMSE (full field) at epoch 6, against persistence at 0.028:

| Run | VRMSE | Ratio to persistence | 65-step rollout, steps 23–64 |
| --- | --- | --- | --- |
| persistence | 0.0283 | 1 | 0.628 |
| A | 0.0052 | 0.18 | 0.453 |
| D | 0.0097 | 0.34 | 0.460 |
| G | 0.0092 | 0.33 | 0.420 |

- D trains stably without norms, residuals or layer-scale, about 3 times better than persistence.
- G is 5–6% ahead of D at every epoch, in both training loss and one-step VRMSE. With twice the parameters, this is not evidence against the symmetry, but not evidence for it either.
- A is far ahead at one step, but its lead disappears over a 65-step rollout. Over steps 23–64, G is lowest and D highest. G beats D on all 12 validation trajectories (paired $t = 4.6$); A cannot be distinguished from either.
- The resumes after the crash and time limits were exact: D's replayed epoch 5 gave training loss 23.3228, identical to the crashed run's.

### 9.3 The learning rate in the short runs collapsed

- The schedule is
  $$\eta(s) \propto \frac{1}{1 + \sqrt{s + 128} - \sqrt{128}}$$
  after warm-up, with $s$ counting scheduler steps since the warm-up ended.
- With one scheduler step per optimiser step, the warm-up and cool-down lengths are multiplied by the 500 steps per epoch, but the offset 128 is not. The rate halves when $\sqrt{s + 128} = 1 + \sqrt{128}$, that is after
  $$s = (1 + \sqrt{128})^2 - 128 = 1 + 2\sqrt{128} \approx 24 \text{ steps}.$$
- So the rate fell from $2 \times 10^{-4}$ at the end of epoch 1 to $1.36 \times 10^{-5}$ (6.8%) by the end of epoch 2, and to $5.6 \times 10^{-6}$ (2.8%) by the end of epoch 5.
- The runs had not converged: the training loss still fell 2.5% in epoch 6, and the one-step VRMSE 3–7% between epochs 4 and 6.
- With one scheduler step per epoch, as in PT9, the same formula takes about 24 epochs to halve the rate. That is the set-up of §8.5.
- The comparisons in §9.2 still stand as comparisons at equal (small) training, but the absolute numbers are not converged ones.

### 9.4 Long rollouts from the epoch-6 checkpoints

- The 12 validation trajectories rolled out for $500 + 5 = 505$ steps. Median full-field VRMSE over the 12:

| Step | 10 | 65 | 100 | 200 | 505 |
| --- | --- | --- | --- | --- | --- |
| persistence | 0.24 | 0.68 | 0.71 | 0.72 | 0.81 |
| A | 0.055 | 0.74 | 1.49 | 124 | $6 \times 10^8$ |
| D | 0.081 | 0.60 | 0.72 | 0.75 | 0.83 |
| G | 0.077 | 0.58 | 0.73 | 0.74 | 0.81 |

- A is best for the first few steps, then diverges on all 12 trajectories. Its full-field VRMSE first reaches 1 at steps 64–119, and the median then grows by a factor of about 160 per 100 steps.
- The divergence is in one field only. At step 300 A's medians are 0.49 for height, 1.06 for velocity_x and $5.9 \times 10^4$ for velocity_y. Its height and velocity_x stay as good as D's and G's for all 505 steps. The videos show velocity_y breaking into saturated stripes from about step 90.
- D and G stay bounded. From about step 100 they level off near 0.78 (median over steps 101–505), just above persistence (0.75). So they are no better than copying the last frame by then, but they do not blow up.
- velocity_x is near 1 for every model and for persistence from step 65 on, so counts of "VRMSE ≥ 1" on the full field partly reflect that field.
- G's lead over D, paired by trajectory: $t = 4.5$ over steps 1–65 (12 of 12), 2.0 over steps 66–200 (9 of 12), 1.6 over steps 201–505 (9 of 12). It fades once both models sit near persistence.
- The boundedness is shared by D and G, so it does not come from the U(1) symmetry. The likely cause is that both have a radial tanh at the input of every sub-block and no residual, so each block's output is bounded whatever its input. Variant B (Walrus weights, no norms or residuals) or E (D plus a residual) would test this.
- Caveat: these are under-trained models (§9.3); A's divergence may not survive proper training.

### 9.5 The 40-epoch runs so far

- Status on the morning of 2026-12-08: A at epoch 5, D at epoch 6, G at epoch 5. No errors.
- Epoch 1 took 32–35 minutes for all three, but later epochs have taken 40–120 minutes (D's epoch 6: about 2 h). The likely cause is contention on `/scratch`, as in the short runs. At that pace each run needs about 60 h, longer than the job chains submitted.
- Gradients are clipped (at norm 10) on about 97% of optimiser steps in epoch 1, with mean norms around 200–250. So the size of each update is set by the clip, not the learning rate. This is the first run with gradient logging; whether PT9 shows the same is not yet checked.
- The training losses are not comparable to the short runs' epoch by epoch, because the schedules differ.

### 9.6 Next

- Let the 40-epoch runs finish, then roll out chosen checkpoints for about 200 steps with videos, and repeat the comparisons of §9.2 and §9.4.
- Variant B or E (6 epochs is enough), to see whether D and G's long-rollout stability comes from dropping the residual path.
- If D still trails G after proper training, deeper D and G, to see whether the gap opens with depth as the theory predicts.
- C, to price the symmetry constraint at equal parameter count.
- Longitude spectra and phase and amplitude errors from the saved rollouts.

---

## 10. References

- N. Iqbal, T. A. Keller, Y. Song, T. Miyato, M. Welling, Spontaneous symmetry breaking and Goldstone modes for deep information propagation, arXiv:2605.14685 (2026).
- M. McCabe et al., Walrus, arXiv:2511.15684 (2025).
- R. Ohana et al., The Well: a large-scale collection of diverse physics simulations for machine learning, arXiv:2412.00568 (2024).
- Y. Dong, J.-B. Cordonnier, A. Loukas, Attention is not all you need: pure attention loses rank doubly exponentially with depth, ICML (2021).
- M. Dehghani et al., Scaling vision transformers to 22 billion parameters, ICML (2023).
- J. Zhu et al., Transformers without normalization, CVPR (2025).
