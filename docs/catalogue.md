# Catalogue of constructions

Follow an abbreviation from the [method tables](results.md) to its definition and Python implementation. MEAN and MAG have distinct entries for the different quantities they act on.

<a id="auxiliary-space"></a>

### AUX · Product of the inspected state with retained auxiliary context

**Expression** $T\times\mathcal U$ for a state space $T$ and auxiliary space $\mathcal U$

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="centered-logit"></a>

### CLOG · Selected logit minus the mean over the classes

**Expression** $\mathbb R$

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="evidence-score"></a>

### EVD · Nonnegative scalar class evidence

**Expression** $[0,\infty)$

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="graph-space"></a>

### GRAPH · Finite graph with the features used by the chosen model

**Expression** $\mathfrak G$

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="image-space"></a>

### IM · RGB image on the input grid with channel values in [0,1]

**Expression** $([0,1]^3)^\Omega$

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="logit-space"></a>

### LOG · Real-valued score of a selected class before normalization

**Expression** $\mathbb R$

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="masked-image-space"></a>

### MSK · RGB image paired with a subset of its pixel grid

**Expression** $\mathcal I\times2^\Omega$

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="nonnegative-space"></a>

### NON · Nonnegative feature vector, optionally one per latent position

**Expression** $[0,\infty)^d$, or $([0,\infty)^d)^G$ for $\mathrm{NON}^G$

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="probability-space"></a>

### PROB · Vector of concept probabilities in the unit cube

**Expression** $[0,1]^k$

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="text-space"></a>

### TXT · Nonempty finite sequence of vocabulary tokens

**Expression** $\mathcal T^+$

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="vector-space"></a>

### VEC · Real feature vector, optionally one per latent position

**Expression** $\mathbb R^d$, or $(\mathbb R^d)^G$ for $\mathrm{VEC}^G$

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="activation-from-localization"></a>

### αᵢ ∘ mᵢ · Activation from localization

**Expression** $\sigma_i(v_i)=\alpha_i(m_i(v_i))$

Apply the chosen aggregator to the localization displayed from one representation. [Python](../src/cxai/catalogue/localization.py#L13)

<a id="affine-head"></a>

### AFF · Affine prediction head

**Expression** $g=a$ for $\mathcal Z=T$

Evaluate the selected class logit on a vector of concept logits. [Python](../src/cxai/catalogue/channels.py#L51)

<a id="allocmax"></a>

### MAX · Maximum allocation

**Expression** $a_i\,\mathbf 1\{s\in M_i\}/|M_i|$ for $M_i=\arg\max_t v_i(t)$

Split a pooled term equally over its maximizing positions. [Python](../src/cxai/catalogue/rules.py#L382)

<a id="allocmean"></a>

### MEAN · Mean coefficient contribution

**Expression** $|G|^{-1}\sum_{s\in G}v_i(s)\,w^\top \mathbf u_i$

Multiply each concept’s mean coefficient by its class weight. Adding the intercept to the resulting contributions recovers the decoded logit. [Python](../src/cxai/catalogue/spatial.py#L136)

<a id="attribute-extractor"></a>

### ATTR · Predicted attributes

**Expression** $h(x)=(p_1(x),\ldots,p_k(x))$

Return all predicted attribute probabilities. [Python](../src/cxai/catalogue/detectors.py#L18)

<a id="change-coordinates"></a>

### LIN · Dictionary change of coordinates

**Latent** $\mathbb R^d$

**Representation** $\mathbb R^k$

**Encoder** $(L(z-\mu))_i$

**Decoder** $\mu+L^\dagger v$

Minimum-norm coefficients of a synthesis dictionary with row atoms. [Python](../src/cxai/catalogue/dictionaries.py#L16)

<a id="class-coefficient"></a>

### COEF · Input-dependent class coefficient

**Expression** $\beta_i$ for $v_i=(p_i,\beta_i)$

Read the multiplier in each (response, coefficient) block. [Python](../src/cxai/catalogue/detectors.py#L98)

<a id="class-term"></a>

### TERM · Affine class contribution

**Representation** $\subseteq\prod_j\mathcal V_j$

**Range** $\mathbb R$

**Expression** $t_i(v_i)$

Multiply each named response by its weight in the selected vocabulary row. [Python](../src/cxai/catalogue/tokens.py#L34)

<a id="coalition"></a>

### GAME · Baseline coalition game

**Expression** $J\mapsto\gamma(v^J)$ with unselected blocks set to the reference

Return a value function retaining observed values only for selected blocks. [Python](../src/cxai/catalogue/rules.py#L155)

<a id="complete"></a>

### REF · Fixed auxiliary reference

**Expression** $E(v,u)=v,\quad D(v)=(v,u^0)$

Keep the named coordinates and fill the auxiliary branch with a fixed reference. [Python](../src/cxai/catalogue/tokens.py#L14)

<a id="components"></a>

### COMP · Direct sum of components

**Latent** $\mathbb R^d$

**Representation** $\prod_i H_i$

**Encoder** $P_i z$

**Decoder** $\sum_i v_i$

Sum ambient component vectors, including the residual block. [Python](../src/cxai/catalogue/dictionaries.py#L100)

<a id="concept-cam"></a>

### CAM · Concept-weighted class field

**Range** $\mathbb R$

**Expression** $I_x(t_i\circ v_i)(\omega)$

Bilinearly align signed class-weighted cell values to the input image. [Python](../src/cxai/catalogue/detectors.py#L278)

<a id="concept-mask"></a>

### MASK · Coefficient mask

**Expression** $\mathbf1\{\psi_{i,x}(d_i(x)(\omega))>\theta_i\}$

Bilinearly resize one field to the image grid and mark values strictly above the midpoint of its range. A constant field gives an empty mask. [Python](../src/cxai/catalogue/spatial.py#L176)

<a id="coordinate"></a>

### CP · Coordinate probe

**Domain** $T\times\mathcal U$

**Codomain** $\mathcal V_i$

**Expression** $v_i$ for $z=(v,u)$

Select the i-th concept block on the last axis. [Python](../src/cxai/catalogue/channels.py#L26)

<a id="cosine"></a>

### COS · Cosine probe

**Expression** $\langle z,u\rangle/(\|z\|_2\|u\|_2)$ for nonzero vectors

Measure cosine similarity on nonzero features and directions. [Python](../src/cxai/catalogue/rules.py#L41)

<a id="coverage"></a>

### MEAN · Mean presence

**Domain** $[0,1]^G$

**Expression** $\frac{1}{|G|}\sum_{s\in G}v_i(s)$

Average a coefficient field on its native scale or a bounded mask for coverage. [Python](../src/cxai/catalogue/rules.py#L54)

<a id="dcr-gate"></a>

### RG · Class-specific relevance gate

**Range** $[0,1]$

**Assumptions** Rule score

**Expression** $q_i(C(x))$

Read gated literal truth and relevance for the selected class. [Python](../src/cxai/catalogue/detectors.py#L60)

<a id="decision"></a>

### AFF · Affine decision score

**Domain** $\mathbb R^d$

**Codomain** $\mathbb R$

**Expression** $\langle\mathbf u_i,z\rangle+b_i$

Return signed distances to concept separators oriented toward the positive examples. [Python](../src/cxai/catalogue/vector.py#L31)

<a id="density-sensitivity"></a>

### SENS · Concept-density sensitivity

**Range** $\mathbb R$

**Assumptions** $g$ and $p_i$ differentiable

**Expression** $r_i^\ddagger(x)=\langle\nabla g(h(x)),\nabla p_i(h(x))\rangle$

Inner product of task-score and concept-density gradients. [Python](../src/cxai/catalogue/detectors.py#L254)

<a id="detector-gradcam"></a>

### GCAM · Detector Grad-CAM

**Expression** $\psi_{i,x}(I_x(b_i)(\omega))$

Weight each feature channel by mean detector gradient and align the positive part. [Python](../src/cxai/catalogue/detectors.py#L290)

<a id="detector-ig"></a>

### IG · Detector integrated gradients

**Range** $\mathbb R$

**Expression** $\operatorname{IG}_\omega(F_i;x,x^0)$

Input contributions for the detector difference relative to a supplied reference. [Python](../src/cxai/catalogue/rules.py#L129)

<a id="exponential-magnitude"></a>

### EXPMAG · Exponential magnitude activation

**Expression** $1-\exp(-|a_i|/b)$, $b>0$

Convert each signed attribution a to bounded relevance 1 − exp(−|a|). [Python](../src/cxai/catalogue/spatial.py#L231)

<a id="exponential-presence"></a>

### EXPSAT · Exponential saturation

**Expression** $1-\exp(-v_i/a)$ for $v_i\ge 0$, $a>0$

Map a nonnegative response to one minus its exponential survival. [Python](../src/cxai/catalogue/rules.py#L28)

<a id="fitted-decoder"></a>

### LS · Least-squares reconstruction from probes

**Expression** $D(v)=[v^\top,1]\,[V,\mathbf 1]^\dagger Z$ for row-stacked calibration data

Keep the probe bank fixed and fit the minimum-norm affine decoder on calibration states. [Python](../src/cxai/catalogue/vector.py#L111)

<a id="focal-head"></a>

### FOC · Focal similarity class head

**Expression** $g(z)=a((\max_{s\in G}z_i(s)-|G|^{-1}\sum_{s\in G}z_i(s))_i)$

Fixed slot assignments give one effective weight per prototype on max minus mean. [Python](../src/cxai/catalogue/detectors.py#L145)

<a id="focal-score"></a>

### FOC · Maximum minus mean similarity

**Expression** $\max_s v_i(s)-|G|^{-1}\sum_s v_i(s)$

Read the strongest response minus the spatial mean. [Python](../src/cxai/catalogue/rules.py#L349)

<a id="gradinput"></a>

### GI · Gradient times input

**Representation** $\subseteq\prod_j\mathcal V_j$ $\mathcal V_j\subseteq\mathbb R^{m_j}$

**Range** $\mathbb R$

**Expression** $\langle\nabla_i\gamma(v),v_i\rangle$

Coordinate contributions at the observed representation for a scalar score. [Python](../src/cxai/catalogue/rules.py#L116)

<a id="group-ae"></a>

### GROUP · Group sparse autoencoder

**Latent** $\mathbb R^d$

**Representation** $\prod_i\mathbb R^{m_i}$

**Encoder** $\mathbf1\{i\in J(z)\}a_i(z)$

**Decoder** $\mathbf b+\sum_i \mathbf U_i v_i$

Keep the highest-norm concept blocks and linearly decode the retained vectors. [Python](../src/cxai/catalogue/dictionaries.py#L229)

<a id="grouped"></a>

### GRP · Grouped Shapley

**Expression** $\mathbb E[\gamma(v^{J\cup\{i\}})-\gamma(v^J)]$ with predecessors sampled by permuting groups and then their members

Owen allocation for a tensor of parts × blocks, averaging both levels of order. [Python](../src/cxai/catalogue/rules.py#L217)

<a id="identity-decoder"></a>

### ID · Identity autoencoder

**Latent** $\mathcal V$

**Representation** $\subseteq\prod_i\mathcal V_i$

**Encoder** $z_i$

**Decoder** $v$

Retain the entire tuple of concept blocks. [Python](../src/cxai/catalogue/channels.py#L12)

<a id="identity-presence"></a>

### ID · Identity readout

**Domain** $[0,1]$

**Expression** $v_i$

Report a coordinate on its native scale. [Python](../src/cxai/catalogue/positions.py#L9)

<a id="identity-relevance"></a>

### ID · Identity relevance

**Expression** $\tau_i(a)=a_i$ on $[0,1]^k$

Retain bounded attribution values as relevances. [Python](../src/cxai/catalogue/rules.py#L66)

<a id="ig"></a>

### IG · Integrated gradients

**Representation** $\subseteq\prod_j\mathcal V_j$ $\mathcal V_j\subseteq\mathbb R^{m_j}$

**Range** $\mathbb R$

**Expression** $\displaystyle\int_0^1\langle\nabla_i\gamma(v(t)),v_i-v_i^0\rangle\,dt$ $v(t)=v^0+t(v-v^0)$

Integrate gradients along the straight path from the reference by Gauss–Legendre quadrature. [Python](../src/cxai/catalogue/vector.py#L139)

<a id="indicator"></a>

### THR · Strict positive decision

**Domain** $\mathbb R$

**Expression** $\mathbf 1\{v_i>\theta\}$

Read presence when the signed separator distance is strictly positive. [Python](../src/cxai/catalogue/vector.py#L72)

<a id="insertion"></a>

### INS · Single-block insertion

**Representation** $\subseteq\prod_j\mathcal V_j$

**Range** $\mathbb R$

**Expression** $\gamma(v^{\{i\}})-\gamma(v^0)$

Change in score when each concept alone takes its observed value. [Python](../src/cxai/catalogue/rules.py#L141)

<a id="interpolation"></a>

### INT · Interpolated response

**Expression** $\psi_{i,x}(I_x(b_i(x))(\omega))$

Bicubic patch alignment followed by within-image min–max normalization. [Python](../src/cxai/catalogue/detectors.py#L191)

<a id="kernel-score"></a>

### KER · Kernel decision score

**Domain** $\mathcal Z$

**Codomain** $\mathbb R$

**Expression** $b+\sum_j a_jK(z_j,z)$

Kernel SVM with signed dual coefficients and intercepts for each concept. [Python](../src/cxai/catalogue/detectors.py#L233)

<a id="kl-fit"></a>

### KLF · Distribution-regularized dictionary loss

**Expression** $\tfrac12\sum_j\|z_j-D(v_j)\|_2^2+\lambda\sum_j\operatorname{KL}(p(z_j)\,\|\,p(D(v_j)))$, $\lambda>0$

Half the squared reconstruction loss plus forward KL at each observation. [Python](../src/cxai/catalogue/dictionaries.py#L343)

<a id="label"></a>

### LABEL · Label disagreement

**Expression** $n^{-1}\sum_{j=1}^n\mathbf1\{u(x_j)\ne u'(x_j)\}$

Fraction of mismatched scalar decisions on the supplied sample. [Python](../src/cxai/catalogue/empirical.py#L23)

<a id="layer-extractor"></a>

### LAY · Latent layer

**Expression** $h=F_\ell$

Read the selected layer of a supplied model. [Python](../src/cxai/catalogue/model.py#L14)

<a id="left-inverse-ae"></a>

### LEFT · Left inverse of an affine encoder

**Latent** $\mathbb R^d$

**Representation** $\mathbb R^k$

**Encoder** $(Az+b_0)_i$

**Decoder** $A^\dagger(v-b_0)$

A full-column-rank probe bank permits exact reconstruction of its source. [Python](../src/cxai/catalogue/dictionaries.py#L43)

<a id="logit-mean"></a>

### LM · Mean-logit readout

**Expression** $\operatorname{sigmoid}(a\,\operatorname{mean}_s\operatorname{logit}(m(s))+b)$ for cell values in $(0,1)$, otherwise zero

Average cell logits and undo any affine calibration used to display them. [Python](../src/cxai/catalogue/rules.py#L360)

<a id="lrp"></a>

### LRP · Channel attribution by relevance propagation

**Representation** $\subseteq\prod_j\mathcal V_j$ $\mathcal V_j\subseteq\mathbb R^{m_j}$

**Range** $\mathbb R$

**Expression** $\sum_{\ell=1}^{m_i}R^{(0)}_{i\ell}(v)$ $\displaystyle R_\ell=\sum_j\frac{a_\ell u_{\ell j}R'_j}{z_j+\epsilon\operatorname{sgn}_+(z_j)}$

Propagate the selected logit to the layer, then sum each channel over space. [Python](../src/cxai/catalogue/channels.py#L72)

<a id="mae"></a>

### MAE · Mean absolute error

**Expression** $n^{-1}\sum_j|u_j-v_j|$

Mean absolute difference between scalar predictions. [Python](../src/cxai/catalogue/empirical.py#L42)

<a id="magnitude"></a>

### MAG · Rational magnitude activation

**Attribution** $\mathbb R$

**Expression** $|a_i|/(1+|a_i|)$

Map a signed term to the paper's bounded magnitude at unit scale. [Python](../src/cxai/catalogue/spatial.py#L219)

<a id="max-pooled-head"></a>

### MP · Maximum-pooled class head

**Expression** $g(z)=a((m_i(\max_{s\in G}z_i(s)))_i)$

Weight per-concept spatial maxima after optional suppression. [Python](../src/cxai/catalogue/detectors.py#L115)

<a id="maximum-absolute"></a>

### MAXAE · Maximum absolute error

**Expression** $\max_j|u_j-v_j|$

Largest absolute difference between scalar predictions. [Python](../src/cxai/catalogue/empirical.py#L53)

<a id="minimum-indicator"></a>

### MIN · All minimizing literals

**Attribution** $[0,1]$

**Expression** $\mathbf1\{a_i=\min_j a_j\}$

Mark every minimizing literal, including all ties. [Python](../src/cxai/catalogue/rules.py#L325)

<a id="nearest"></a>

### NC · Nearest-centre membership

**Latent** $\mathbb R^d$

**Representation** $H_k$

**Encoder** $\mathbf1\{j(z)=i\}$ $j(z)\in\arg\min_j\|z-\mathbf u_j\|_2$

**Decoder** $\sum_i v_i \mathbf u_i$

Encode by one-hot Euclidean nearest-centre assignment. Ties take the first index. [Python](../src/cxai/catalogue/cluster.py#L13)

<a id="nmf"></a>

### NMF · Nonnegative matrix factorization

**Latent** $[0,\infty)^d$

**Representation** $[0,\infty)^k$

**Encoder** $n_i(z)=t_i^\star$ for $t^\star$ in $\displaystyle\arg\min_{t\in\mathcal V}\!\left\|z-\textstyle\sum_j t_j \mathbf u_j\right\|_2^2$

**Decoder** $\sum_i v_i \mathbf u_i$

With dictionary rows fixed, encode each cell by nonnegative least squares. Decode by summing the rows weighted by their coefficients. The CPU NNLS solver requires independent rows so each cell has a unique encoding. [Python](../src/cxai/catalogue/spatial.py#L33)

<a id="nonzero-contribution"></a>

### NZ · Nonzero contribution

**Attribution** $\mathbb R$

**Expression** $\mathbf1\{a_i\ne0\}$

Mark concepts with a nonzero signed contribution. [Python](../src/cxai/catalogue/rules.py#L337)

<a id="norm-map"></a>

### NORM · Component magnitude field

**Expression** $\psi_{i,x}(I_x(n_i)(\omega))$

Return one Euclidean norm per position of a vector-valued component. [Python](../src/cxai/catalogue/detectors.py#L267)

<a id="occlude"></a>

### OCC · Concept occlusion

**Representation** $\subseteq\prod_j\mathcal V_j$

**Range** $\mathbb R$

**Expression** $\gamma(v)-\gamma(v^{I\setminus\{i\}})$

Replace each block by the reference in turn and return the resulting decrease in score. [Python](../src/cxai/catalogue/cluster.py#L54)

<a id="occurrence"></a>

### MAX · Maximum occurrence

**Domain** $[0,1]^G$

**Expression** $\max_{s\in G}v_i(s)$

Read the strongest bounded patch response. [Python](../src/cxai/catalogue/detectors.py#L175)

<a id="paired-contribution"></a>

### PAIR · Response and coefficient

**Representation** $(\mathbb R^2)^k$

**Range** $\mathbb R^2$

**Expression** $(p_i,\beta_i)$ for $v_i=(p_i,\beta_i)$

Retain the response and local weight of each concept, with concepts on the last axis. [Python](../src/cxai/catalogue/detectors.py#L327)

<a id="pca"></a>

### PCA · Principal component autoencoder

**Latent** $\mathbb R^d$

**Representation** $\mathbb R^k$

**Encoder** $\langle \mathbf u_i,z-\mu\rangle$

**Decoder** $\mu+\sum_i v_i \mathbf u_i$

Center features and project onto the leading right singular vectors. [Python](../src/cxai/catalogue/dictionaries.py#L323)

<a id="pooled-head"></a>

### GAP · Pooled affine head

**Expression** $g(z)=a\bigl(|G|^{-1}\sum_{s\in G}z(s)\bigr)$ for $\mathcal Z=T^G$

Mean over cells followed by the selected affine class functional. [Python](../src/cxai/catalogue/spatial.py#L111)

<a id="positive-contribution"></a>

### POS · Positive contribution

**Attribution** $\mathbb R$

**Expression** $\mathbf1\{a_i>0\}$

Mark strictly positive signed contributions. [Python](../src/cxai/catalogue/rules.py#L77)

<a id="positive-sensitivity"></a>

### POS · Positive directional sensitivity

**Range** $\mathbb R$

**Assumptions** $g$ and $p_i$ differentiable

**Expression** $\mathbf1\{r_i^\ddagger(x)>0\}$

Test whether the original logit increases along each oriented concept direction. [Python](../src/cxai/catalogue/vector.py#L98)

<a id="probability-head"></a>

### PAFF · Probability head

**Expression** $g=S\circ a$ for $\mathcal Z=T$

Apply a fitted affine multiclass classifier and return its softmax distribution. [Python](../src/cxai/catalogue/detectors.py#L158)

<a id="recovery-max"></a>

### MAX · Maximum contribution

**Attribution** $\mathbb R$

**Range** $\mathbb R$

**Expression** $\max_i a_i$

Recover a scalar by taking the maximum over concept contributions. [Python](../src/cxai/catalogue/model.py#L70)

<a id="recovery-min"></a>

### MIN · DCR score recovery

**Attribution** $[0,1]$

**Range** $[0,1]$

**Expression** $\min_i a_i$

Take the minimum gated truth degree. [Python](../src/cxai/catalogue/rules.py#L310)

<a id="recovery-product"></a>

### SP · Sum of products

**Attribution** $\mathbb R^2$

**Range** $\mathbb R$

**Expression** $\sum_i p_i \beta_i$

Sum the products of the paired responses and coefficients in additive SENN. [Python](../src/cxai/catalogue/detectors.py#L340)

<a id="recovery-sum"></a>

### RS · Sum of concept contributions with a reference score

**Attribution** $\mathbb R$

**Range** $\mathbb R$

**Expression** $b+\sum_i a_i$

Add the reference score to the sum of scalar concept contributions. [Python](../src/cxai/catalogue/model.py#L41)

<a id="region"></a>

### REG · Region Shapley

**Expression** $\phi_S/|S|$ per pixel in region $S$ with Shapley value $\phi_S$

Split each exact region value equally over pixels belonging to that region. [Python](../src/cxai/catalogue/rules.py#L248)

<a id="region-replacement-map"></a>

### RPL · Region replacement allocation

**Expression** $a_i b_i(\omega)/\sum_{\nu} b_i(\nu)$ for the chosen replacement weights, with positive mass required for nonzero targets

Replace each region with reference pixels. Allocate each target over regions in proportion to detector drops or absolute attribution changes, uniformly within a region. With include_insertion, also count the response to inserting the region into the reference. A nonzero target requires a nonzero response. [Python](../src/cxai/catalogue/spatial.py#L313)

<a id="relative-magnitude"></a>

### REL · Relative magnitude

**Expression** $|a_i|/\sum_j|a_j|$ for nonzero mass, otherwise zero

Normalize absolute contributions across concepts; return zero at zero mass. [Python](../src/cxai/catalogue/rules.py#L89)

<a id="relevance-from-attribution"></a>

### rΦ · Relevance from attribution

**Expression** $r_i(x)=\tau_i(\Phi(C(x)))$

Apply the relevance activation to the attribution for the given concept representation. [Python](../src/cxai/catalogue/model.py#L30)

<a id="relmap"></a>

### MAG · Magnitude allocation

**Range** $[0,1]$

**Expression** $\displaystyle\frac{r_i(x)|b_i(\omega)|}{\sum_{\omega'\in\Omega}|b_i(\omega')|}$

Distribute each concept’s relevance in proportion to absolute pixel contributions. A zero field with zero relevance receives a zero allocation. [Python](../src/cxai/catalogue/spatial.py#L244)

<a id="replacement-relevance"></a>

### REP · Change under latent replacement

**Range** Any set

**Assumptions** Any model

**Expression** $\delta(f(x),g(T_i(h(x))))$

Zero each named coordinate with the auxiliary state held at its observed value. Read each logit change with the bounded magnitude rule. [Python](../src/cxai/catalogue/tokens.py#L47)

<a id="replicate"></a>

### REP · Response on the native position grid

**Expression** $b_i(x)(U_x(\omega))$

Read the response of concept i at each input position in signal order. [Python](../src/cxai/catalogue/positions.py#L21)

<a id="rescale-native"></a>

### ATAN · Bounded native activation

**Expression** $\tfrac12+\arctan(t)/\pi$ for native score $t$

Apply 1/2 + arctan(t)/π to the native scalar score t of one block. The rescaling is strictly increasing in exact arithmetic. [Python](../src/cxai/catalogue/rules.py#L405)

<a id="rmse"></a>

### RMSE · Root mean square error

**Expression** $\bigl(n^{-1}\sum_{j=1}^n\|u(x_j)-u'(x_j)\|^2\bigr)^{1/2}$

Root mean squared Euclidean distance across the supplied observations. [Python](../src/cxai/catalogue/empirical.py#L11)

<a id="rule-relevance"></a>

### DCR · Gated literal truth

**Representation** $(\mathbb R^m\times[0,1])^k$

**Range** $[0,1]$

**Expression** $t_i(v)=\max\{1-q_i(v),\delta_i\}$

Collect gated truth degrees, one per literal. [Python](../src/cxai/catalogue/detectors.py#L83)

<a id="saturating-presence"></a>

### SAT · Rational saturation

**Domain** $[0,\infty)$

**Expression** $v_i/(a+v_i)$, $a>0$

Bound a nonnegative coordinate at a fixed positive scale. [Python](../src/cxai/catalogue/rules.py#L14)

<a id="scale-concept"></a>

### SCALE · Allocation over a token response

**Expression** $a_i w_{ti}/\sum_s w_{si}$ for nonnegative weights of positive mass. Zero mass requires $a_i=0$ and gives a zero map.

Distribute each signed or bounded target in proportion to its nonnegative token weights. [Python](../src/cxai/catalogue/tokens.py#L64)

<a id="segment-probe"></a>

### SEG · Thresholded channel segmentation probe

**Domain** $(\mathbb R^d)^G$

**Codomain** $[0,1]^G$

**Expression** $\sigma_{\rm sig}\circ(\sum_j\beta_j B_j(z))$

Logistic readout of thresholded feature channels at each cell. [Python](../src/cxai/catalogue/detectors.py#L204)

<a id="sensitivity-magnitude"></a>

### MAG · Magnitude of directional sensitivity

**Expression** $1-\exp(-|\langle\nabla g(z),\nabla p_i(z)\rangle|/a)$, $a>0$

Bound the inner product of latent score and probe gradients. [Python](../src/cxai/catalogue/rules.py#L101)

<a id="shapley"></a>

### SH · Baseline Shapley

**Representation** $\subseteq\prod_j\mathcal V_j$

**Range** $\mathbb R$

**Expression** $\mathbb E_J[\gamma(v^{J\cup\{i\}})-\gamma(v^J)]$

Exact Shapley allocation to concept blocks along the last axis. [Python](../src/cxai/catalogue/rules.py#L204)

<a id="shapley-allocation"></a>

### SH · Exact coalition allocation

**Expression** $\mathbb E[F(J\cup\{i\})-F(J)]$ for predecessors $J$ in a uniform random permutation

Average marginal contributions over predecessor sets with permutation weights. [Python](../src/cxai/catalogue/rules.py#L173)

<a id="sigmoid"></a>

### SIG · Sigmoid activation

**Domain** $\mathbb R$

**Expression** $(1+\exp(-v_i))^{-1}$

Read estimated concept presence from its logit. [Python](../src/cxai/catalogue/channels.py#L39)

<a id="sigmoid-gate"></a>

### GATE · Shared sigmoid gate

**Domain** $\mathbb R^{2m}$

**Expression** $\sigma_{\rm sig}(a(v_i))$ for affine $a$

Apply the shared affine scorer to a pair of concept embeddings. [Python](../src/cxai/catalogue/detectors.py#L28)

<a id="signed-sum"></a>

### SIGN · Signed input contributions

**Range** $\mathbb R$

**Expression** $b_i(\omega)$

Retain the signed contributions already indexed by input position and concept. [Python](../src/cxai/catalogue/channels.py#L90)

<a id="similarity-ae"></a>

### SIM · Thresholded normalized similarities

**Latent** $(\mathbb R^d)^G$

**Representation** $([0,1]^G)^k$

**Encoder** $s\mapsto p_i(z(s))$

**Decoder** $D_\star(v)$

Threshold cosine similarities, L2-normalize retained scores and apply a fitted decoder. [Python](../src/cxai/catalogue/dictionaries.py#L289)

<a id="smoothgrad"></a>

### SG · Concept SmoothGrad

**Expression** $n^{-1}\sum_j\nabla\gamma(v+\epsilon_j)$

Average gradients at the supplied draws of centered Gaussian noise. [Python](../src/cxai/catalogue/rules.py#L269)

<a id="sobol"></a>

### SOB · Total Sobol indices

**Range** $\mathbb R$

**Assumptions** Scalar score

**Expression** $\displaystyle\frac{\mathbb E[\operatorname{Var}(Q_v\mid M_{-i})]}{\operatorname{Var}(Q_v)}$

Jansen estimate with two independent samples of concept masks, one per row. [Python](../src/cxai/catalogue/rules.py#L282)

<a id="sparseae"></a>

### SAE · Rectified sparse autoencoder

**Latent** $\mathbb R^d$

**Representation** $[0,\infty)^k$

**Encoder** $\max(0,a_i(z))$

**Decoder** $\mathbf b+\sum_i v_i \mathbf u_i$

Rectify affine analysis coefficients and synthesize with a fitted affine decoder. [Python](../src/cxai/catalogue/dictionaries.py#L169)

<a id="spatial-cap"></a>

### CAP · Capped spatial sum

**Domain** $[0,1]^\Omega$

**Range** $[0,1]$

**Expression** $\min\{1,\sum_{\omega\in\Omega}m(\omega)\}$

Sum bounded pixel allocations per concept and cap at one. [Python](../src/cxai/catalogue/spatial.py#L274)

<a id="spatial-last"></a>

### LAST · Final position response

**Domain** $T^\Omega$

**Range** $T$

**Expression** $m(\omega_{\rm last})$

Read the final position, such as the last token or the designated node in signal order. [Python](../src/cxai/catalogue/positions.py#L32)

<a id="spatial-max"></a>

### MAX · Mask occurrence

**Domain** $I^\Omega$

**Range** $I$

**Expression** $\max_{\omega\in\Omega}m(\omega)$

Take the strongest field response over the selected positions. [Python](../src/cxai/catalogue/spatial.py#L287)

<a id="spatial-mean"></a>

### MEAN · Mask coverage

**Domain** $I^\Omega$

**Range** $I$

**Expression** $|\Omega|^{-1}\sum_{\omega\in\Omega}m(\omega)$

Take the mean of a binary mask to report the fraction of marked pixels. [Python](../src/cxai/catalogue/spatial.py#L300)

<a id="spatial-sum"></a>

### SUM · Spatial sum

**Domain** $\mathbb R^\Omega$

**Range** $\mathbb R$

**Expression** $\sum_{\omega\in\Omega}m(\omega)$

Sum pixel contributions separately for each concept. [Python](../src/cxai/catalogue/spatial.py#L261)

<a id="stored-presence"></a>

### PRES · Stored truth degree

**Domain** $\mathcal U\times[0,1]$

**Expression** $p$ for $v_i=(u,p)$

Read the truth degree appended to an embedding. [Python](../src/cxai/catalogue/detectors.py#L46)

<a id="subspace"></a>

### SUB · Projection onto a direct summand

**Domain** $\mathbb R^d$

**Codomain** $H$

**Expression** $Pz$

Oblique components in the supplied column bases plus the orthogonal residual. [Python](../src/cxai/catalogue/dictionaries.py#L114)

<a id="suffix-head"></a>

### SUF · Model suffix

**Expression** $g=S_\ell$

Evaluate the original model from the selected latent state to its selected score. [Python](../src/cxai/catalogue/vector.py#L15)

<a id="support-scores"></a>

### SUPP · Allocation on a singleton support

**Expression** $a_i\,\mathbf 1\{\omega=\omega_*\}$ with $\omega_*$ the last node in localization order

Place each concept term on the designated (last) node in localization order. [Python](../src/cxai/catalogue/cluster.py#L84)

<a id="topk-ae"></a>

### TOP · Top-k sparse autoencoder

**Latent** $\mathbb R^d$

**Representation** $[0,\infty)^k$

**Encoder** $\mathbf1\{i\in J_K(z)\}\max\{0,a_i(z)\}$

**Decoder** $\mathbf b+\sum_i v_i \mathbf u_i$

Keep the largest positive coefficients at each position. [Python](../src/cxai/catalogue/dictionaries.py#L208)

<a id="total-variation"></a>

### TV · Mean total variation

**Expression** $(2n)^{-1}\sum_{j=1}^n\|u(x_j)-u'(x_j)\|_1$

Empirical mean of half the L1 distance between categorical distributions. [Python](../src/cxai/catalogue/empirical.py#L64)

<a id="transfer"></a>

### TR · Transfer of cell contributions

**Range** $\mathbb R$

**Expression** $\displaystyle\frac{a_i(U_x(\omega))}{|U_x^{-1}(\{U_x(\omega)\})|}$

Divide each latent cell’s signed contribution equally among its assigned input pixels. Summing over the pixels preserves the contribution. [Python](../src/cxai/catalogue/spatial.py#L197)

<a id="union"></a>

### UNION · Union of segment supports

**Expression** $\mathbf1\{\omega\in\bigcup\mathcal S_i(x)\}$

Take the union along the first (segment) axis. [Python](../src/cxai/catalogue/rules.py#L394)
