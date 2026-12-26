# THEORY — Pulsed Gated-Host Hypothesis (PGHH v2.0)

## 1. Core Metaphor & Hypothesis

The **Dry Riverbed** is the innate, evolutionarily sculpted *Drosophila* connectome (FlyWire; ~139,000 neurons, millions of directed signed synapses). Even with frozen weights, routing sensory flow across the riverbed produces adaptive sensorimotor behavior (e.g., sugar-driven proboscis extension via MN9 and bitter-driven suppression).

**PGHH v2.0** asks how a biological spiking connectome can remain plastic enough to learn **without erasing its innate riverbed or collapsing into epileptic saturation**:

- **Continuous ungated plasticity ("erosion")** under sustained sensory drive steadily destabilizes recurrent feedback loops (Phase 1 hypothesis: either runaway saturation or weight blowup/collapse).
- **Pulsed, error-gated neuromodulation** ($M(t)$ gated by prediction-error pulses $\text{PE}^+ / \text{PE}^-$) combined with structural banks (freezing core innate pathways, restricting plasticity to adaptive sub-circuits, and homeostatic regulation) is hypothesized to carve new channels only when surprise occurs while preserving baseline sensorimotor competence.

This repository treats PGHH v2.0 strictly as a **falsifiable** empirical program: every phase specifies quantitative Pass/Fail gates executed on the real FlyWire connectome without hidden backpropagation.

## 2. Phase 0 Dynamics — Shiu et al. (2024) LIF Model

Matching `philshiu/Drosophila_brain_model/model.py`, each neuron $i \in \{0,\dots,N-1\}$ across batch lanes $b \in \{0,\dots,B-1\}$ evolves under discrete-time Leaky Integrate-and-Fire (LIF) equations with $\Delta t = 0.1\,\text{ms}$:

$$\frac{dv}{dt} = \frac{v_{\text{rest}} - v + g}{\tau_m}, \qquad \frac{dg}{dt} = -\frac{g}{\tau_{\text{syn}}}$$

- **Resting / Reset potential:** $v_{\text{rest}} = v_{\text{reset}} = -52.0\,\text{mV}$
- **Spike threshold:** $v_{\text{th}} = -45.0\,\text{mV}$
- **Membrane time constant:** $\tau_m = 20.0\,\text{ms}$
- **Synaptic decay time constant:** $\tau_{\text{syn}} = 5.0\,\text{ms}$
- **Absolute refractory period:** $t_{\text{ref}} = 2.2\,\text{ms}$ (set to $0\,\text{ms}$ on externally Poisson-stimulated sensory neurons, matching Shiu et al.)
- **Axonal/synaptic delay:** $t_{\text{delay}} = 1.8\,\text{ms}$ (18 steps at $\Delta t = 0.1\,\text{ms}$)
- **Unit synaptic weight:** $w_{\text{syn}} = 0.275\,\text{mV}$ per FlyWire synapse count, signed by neurotransmitter polarity (`Excitatory x Connectivity`).
- **On spike:** $v \leftarrow v_{\text{reset}}$, $g \leftarrow 0\,\text{mV}$ (exact Shiu et al. reset rule).
- **External Poisson input:** Direct voltage impulse $v \leftarrow v + w_{\text{syn}} \cdot f_{\text{poi}}$ with $f_{\text{poi}} = 250$ ($68.75\,\text{mV}$), matching `PoissonInput(target_var='v', weight=w_syn*f_poi)` in Shiu et al.

Synaptic integration is computed as a single batched sparse matrix-matrix multiply (`SpMM`) on CUDA:

$$I_{\text{syn}}(t) = W_{\text{csr}} \, s(t - t_{\text{delay}}), \qquad W_{\text{csr}} \in \mathbb{R}^{N \times N}, \; s \in \{0, 1\}^{N \times B}$$

## 3. Phase 1 Dynamics — Raw Ungated 3-Factor STDP ("Controlled Erosion")

To split static and plastic synapses without rebuilding the CSR matrix at every step:

$$W(t) = W_{\text{frozen, csr}} + W_{\text{plastic, coo}}(t)$$

On each plastic edge $k = (j \to i)$ with Dale's-law sign $\sigma_k \in \{+1, -1\}$:

- **Pre-synaptic trace** ($\tau_+ = 20\,\text{ms}$): $x_{\text{pre}}[j] \leftarrow x_{\text{pre}}[j] e^{-\Delta t / \tau_+} + s_j(t)$
- **Post-synaptic trace** ($\tau_- = 20\,\text{ms}$): $x_{\text{post}}[i] \leftarrow x_{\text{post}}[i] e^{-\Delta t / \tau_-} + s_i(t)$
- **Eligibility trace** ($\tau_e = 500\,\text{ms}$):
  $$e_k(t) \leftarrow e_k(t) e^{-\Delta t / \tau_e} + A_+ x_{\text{pre}}[j] s_i(t) - A_- x_{\text{post}}[i] s_j(t)$$
- **Ungated weight update** (constant neuromodulatory wash $M(t) = 1.0$, NO homeostasis, NO $\text{PE}^+ / \text{PE}^-$ gating, NO upper weight clipping; optional Dale's-law sign floor $\sigma_k w_k \ge 0$):
  $$\Delta w_k = \sigma_k \cdot \eta \cdot M(t) \cdot e_k(t)$$

Under sustained sensory drive, positive feedback between potentiated recurrent excitatory loops and elevated firing rates drives uncontrolled drift—verifying that raw 3-factor STDP must be stabilized before associative learning can be attempted.

## 4. Roadmap for Phases 2–4

- **Phase 2 (Homeostatic Banks):** Synaptic scaling / intrinsic rate homeostasis and structural anchoring relative to $w_{\text{init}}$ (testing stability without losing sugar/bitter selectivity).
- **Phase 3 (Pulsed PE Gating):** Sparse temporal modulation $M(t) = g(\text{PE}^+(t), \text{PE}^-(t))$ comparing continuous wash vs pulsed gating on credit assignment and catastrophic forgetting.
- **Phase 4 (Falsification & Stress):** Reversal learning, distractor robustness, long-horizon drift, and negative controls.

## 5. Primary Reference

- Shiu, P. K., Sterne, G. R., Spiller, N., Franconville, R., Sandoval, A., Zhou, J., Simha, N., Yu, C. H., Reimann, M., Jefferis, G. S. X. E., Murthy, M., Dorkenwald, S., & Scott, K. (2024). *A Drosophila computational brain model reveals sensorimotor processing.* Nature / `https://github.com/philshiu/Drosophila_brain_model`.
