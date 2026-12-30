# Catalogue of constructions

Follow an abbreviation from the [method tables](results.md) to its definition and Python implementation. MEAN and MAG have distinct entries for the different quantities they act on.

<a id="auxiliary-space"></a>

### AUX · Product of the inspected state with retained auxiliary context

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="centered-logit"></a>

### CLOG · Selected logit minus the mean over the classes

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="evidence-score"></a>

### EVD · Nonnegative scalar class evidence

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="graph-space"></a>

### GRAPH · Finite graph with the features used by the chosen model

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="image-space"></a>

### IM · RGB image on the input grid with channel values in [0,1]

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="logit-space"></a>

### LOG · Real-valued score of a selected class before normalization

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="masked-image-space"></a>

### MSK · RGB image paired with a subset of its pixel grid

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="nonnegative-space"></a>

### NON · Nonnegative feature vector, optionally one per latent position

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="probability-space"></a>

### PROB · Vector of concept probabilities in the unit cube

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="text-space"></a>

### TXT · Nonempty finite sequence of vocabulary tokens

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="vector-space"></a>

### VEC · Real feature vector, optionally one per latent position

[Space definitions](../src/cxai/catalogue/spaces.py)

<a id="activation-from-localization"></a>

### αᵢ ∘ mᵢ · Activation from localization

Apply the chosen aggregator to the localization displayed from one representation. [Python](../src/cxai/catalogue/localization.py#L13)

<a id="affine-head"></a>

### AFF · Affine prediction head

Evaluate the selected class logit on a vector of concept logits. [Python](../src/cxai/catalogue/channels.py#L30)

<a id="allocmax"></a>

### MAX · Maximum allocation

Split a pooled term equally over its maximizing positions. [Python](../src/cxai/catalogue/rules.py#L243)

<a id="allocmean"></a>

### MEAN · Mean coefficient contribution

Multiply each concept’s mean coefficient by its class weight. Adding the intercept to the resulting contributions recovers the decoded logit. [Python](../src/cxai/catalogue/spatial.py#L123)

<a id="attribute-extractor"></a>

### ATTR · Predicted attributes

Return all predicted attribute probabilities. [Python](../src/cxai/catalogue/detectors.py#L18)

<a id="change-coordinates"></a>

### LIN · Dictionary change of coordinates

Minimum-norm coefficients of a synthesis dictionary with row atoms. [Python](../src/cxai/catalogue/dictionaries.py#L13)

<a id="class-coefficient"></a>

### COEF · Input-dependent class coefficient

Read the multiplier in each (response, coefficient) block. [Python](../src/cxai/catalogue/detectors.py#L67)

<a id="class-term"></a>

### TERM · Affine class contribution

Multiply each named response by its weight in the selected vocabulary row. [Python](../src/cxai/catalogue/tokens.py#L29)

<a id="coalition"></a>

### GAME · Baseline coalition game

Return a value function retaining observed values only for selected blocks. [Python](../src/cxai/catalogue/rules.py#L84)

<a id="complete"></a>

### REF · Fixed auxiliary reference

Keep the named coordinates and fill the auxiliary branch with a fixed reference. [Python](../src/cxai/catalogue/tokens.py#L14)

<a id="components"></a>

### COMP · Direct sum of components

Sum ambient component vectors, including the residual block. [Python](../src/cxai/catalogue/dictionaries.py#L52)

<a id="concept-cam"></a>

### CAM · Concept-weighted class field

Bilinearly align signed class-weighted cell values to the input image. [Python](../src/cxai/catalogue/detectors.py#L186)

<a id="concept-mask"></a>

### MASK · Coefficient mask

Bilinearly resize one field to the image grid and mark values strictly above the midpoint of its range. A constant field gives an empty mask. [Python](../src/cxai/catalogue/spatial.py#L158)

<a id="coordinate"></a>

### CP · Coordinate probe

Select the i-th concept block on the last axis. [Python](../src/cxai/catalogue/channels.py#L18)

<a id="cosine"></a>

### COS · Cosine probe

Measure cosine similarity on nonzero features and directions. [Python](../src/cxai/catalogue/rules.py#L22)

<a id="coverage"></a>

### MEAN · Mean presence

Average a coefficient field on its native scale or a bounded mask for coverage. [Python](../src/cxai/catalogue/rules.py#L30)

<a id="dcr-gate"></a>

### RG · Class-specific relevance gate

Read gated literal truth and relevance for the selected class. [Python](../src/cxai/catalogue/detectors.py#L43)

<a id="decision"></a>

### AFF · Affine decision score

Return signed distances to concept separators oriented toward the positive examples. [Python](../src/cxai/catalogue/vector.py#L26)

<a id="density-sensitivity"></a>

### SENS · Concept-density sensitivity

Inner product of task-score and concept-density gradients. [Python](../src/cxai/catalogue/detectors.py#L174)

<a id="detector-gradcam"></a>

### GCAM · Detector Grad-CAM

Weight each feature channel by mean detector gradient and align the positive part. [Python](../src/cxai/catalogue/detectors.py#L192)

<a id="detector-ig"></a>

### IG · Detector integrated gradients

Input contributions for the detector difference relative to a supplied reference. [Python](../src/cxai/catalogue/rules.py#L71)

<a id="fitted-decoder"></a>

### LS · Least-squares reconstruction from probes

Keep the probe bank fixed and fit the minimum-norm affine decoder on calibration states. [Python](../src/cxai/catalogue/vector.py#L86)

<a id="focal-head"></a>

### FOC · Focal similarity class head

Fixed slot assignments give one effective weight per prototype on max minus mean. [Python](../src/cxai/catalogue/detectors.py#L100)

<a id="focal-score"></a>

### FOC · Maximum minus mean similarity

Read the strongest response minus the spatial mean. [Python](../src/cxai/catalogue/rules.py#L220)

<a id="gradinput"></a>

### GI · Gradient times input

Coordinate contributions at the observed representation for a scalar score. [Python](../src/cxai/catalogue/rules.py#L65)

<a id="group-ae"></a>

### GROUP · Group sparse autoencoder

Keep the highest-norm concept blocks and linearly decode the retained vectors. [Python](../src/cxai/catalogue/dictionaries.py#L150)

<a id="grouped"></a>

### GRP · Grouped Shapley

Owen allocation for a tensor of parts × blocks, averaging both levels of order. [Python](../src/cxai/catalogue/rules.py#L129)

<a id="identity-decoder"></a>

### ID · Identity autoencoder

Retain the entire tuple of concept blocks. [Python](../src/cxai/catalogue/channels.py#L12)

<a id="identity-presence"></a>

### ID · Identity readout

Report a coordinate on its native scale. [Python](../src/cxai/catalogue/positions.py#L9)

<a id="identity-relevance"></a>

### ID · Identity relevance

Retain bounded attribution values as relevances. [Python](../src/cxai/catalogue/rules.py#L36)

<a id="ig"></a>

### IG · Integrated gradients

Integrate gradients along the straight path from the reference by Gauss–Legendre quadrature. [Python](../src/cxai/catalogue/vector.py#L109)

<a id="indicator"></a>

### THR · Strict positive decision

Read presence when the signed separator distance is strictly positive. [Python](../src/cxai/catalogue/vector.py#L60)

<a id="insertion"></a>

### INS · Single-block insertion

Change in score when each concept alone takes its observed value. [Python](../src/cxai/catalogue/rules.py#L77)

<a id="interpolation"></a>

### INT · Interpolated response

Bicubic patch alignment followed by within-image min–max normalization. [Python](../src/cxai/catalogue/detectors.py#L130)

<a id="kernel-score"></a>

### KER · Kernel decision score

Kernel SVM with signed dual coefficients and intercepts for each concept. [Python](../src/cxai/catalogue/detectors.py#L160)

<a id="kl-fit"></a>

### KLF · Distribution-regularized dictionary loss

Half the squared reconstruction loss plus forward KL at each observation. [Python](../src/cxai/catalogue/dictionaries.py#L232)

<a id="label"></a>

### LABEL · Label disagreement

Fraction of mismatched scalar decisions on the supplied sample. [Python](../src/cxai/catalogue/empirical.py#L18)

<a id="layer-extractor"></a>

### LAY · Latent layer

Read the selected layer of a supplied model. [Python](../src/cxai/catalogue/model.py#L14)

<a id="left-inverse-ae"></a>

### LEFT · Left inverse of an affine encoder

A full-column-rank probe bank permits exact reconstruction of its source. [Python](../src/cxai/catalogue/dictionaries.py#L32)

<a id="logit-mean"></a>

### LM · Mean-logit readout

Average cell logits and undo any affine calibration used to display them. [Python](../src/cxai/catalogue/rules.py#L226)

<a id="lrp"></a>

### LRP · Channel attribution by relevance propagation

Propagate the selected logit to the layer, then sum each channel over space. [Python](../src/cxai/catalogue/channels.py#L42)

<a id="mae"></a>

### MAE · Mean absolute error

Mean absolute difference between scalar predictions. [Python](../src/cxai/catalogue/empirical.py#L32)

<a id="magnitude"></a>

### MAG · Magnitude activation

Convert each signed attribution a to bounded relevance 1 − exp(−|a|). [Python](../src/cxai/catalogue/spatial.py#L190)

<a id="max-pooled-head"></a>

### MP · Maximum-pooled class head

Weight per-concept spatial maxima after optional suppression. [Python](../src/cxai/catalogue/detectors.py#L79)

<a id="maximum-absolute"></a>

### MAXAE · Maximum absolute error

Largest absolute difference between scalar predictions. [Python](../src/cxai/catalogue/empirical.py#L38)

<a id="minimum-indicator"></a>

### MIN · All minimizing literals

Mark every minimizing literal, including all ties. [Python](../src/cxai/catalogue/rules.py#L208)

<a id="nearest"></a>

### NC · Nearest-centre membership

Encode by one-hot Euclidean nearest-centre assignment. Ties take the first index. [Python](../src/cxai/catalogue/cluster.py#L13)

<a id="nmf"></a>

### NMF · Nonnegative matrix factorization

With dictionary rows fixed, encode each cell by nonnegative least squares. Decode by summing the rows weighted by their coefficients. The CPU NNLS solver requires independent rows so each cell has a unique encoding. [Python](../src/cxai/catalogue/spatial.py#L33)

<a id="nonzero-contribution"></a>

### NZ · Nonzero contribution

Mark concepts with a nonzero signed contribution. [Python](../src/cxai/catalogue/rules.py#L214)

<a id="norm-map"></a>

### NORM · Component magnitude field

Return one Euclidean norm per position of a vector-valued component. [Python](../src/cxai/catalogue/detectors.py#L180)

<a id="occlude"></a>

### OCC · Concept occlusion

Replace each block by the reference in turn and return the resulting decrease in score. [Python](../src/cxai/catalogue/cluster.py#L46)

<a id="occurrence"></a>

### MAX · Maximum occurrence

Read the strongest bounded patch response. [Python](../src/cxai/catalogue/detectors.py#L120)

<a id="paired-contribution"></a>

### PAIR · Response and coefficient

Retain the response and local weight of each concept, with concepts on the last axis. [Python](../src/cxai/catalogue/detectors.py#L224)

<a id="pca"></a>

### PCA · Principal component autoencoder

Center features and project onto the leading right singular vectors. [Python](../src/cxai/catalogue/dictionaries.py#L220)

<a id="pooled-head"></a>

### GAP · Pooled affine head

Mean over cells followed by the selected affine class functional. [Python](../src/cxai/catalogue/spatial.py#L103)

<a id="positive-contribution"></a>

### POS · Positive contribution

Mark strictly positive signed contributions. [Python](../src/cxai/catalogue/rules.py#L42)

<a id="positive-sensitivity"></a>

### POS · Positive directional sensitivity

Test whether the original logit increases along each oriented concept direction. [Python](../src/cxai/catalogue/vector.py#L80)

<a id="probability-head"></a>

### PAFF · Probability head

Apply a fitted affine multiclass classifier and return its softmax distribution. [Python](../src/cxai/catalogue/detectors.py#L108)

<a id="recovery-max"></a>

### MAX · Maximum contribution

Recover a scalar by taking the maximum over concept contributions. [Python](../src/cxai/catalogue/model.py#L55)

<a id="recovery-min"></a>

### MIN · DCR score recovery

Take the minimum gated truth degree. [Python](../src/cxai/catalogue/rules.py#L200)

<a id="recovery-product"></a>

### SP · Sum of products

Sum the products of the paired responses and coefficients in additive SENN. [Python](../src/cxai/catalogue/detectors.py#L230)

<a id="recovery-sum"></a>

### RS · Sum of concept contributions with a reference score

Add the reference score to the sum of scalar concept contributions. [Python](../src/cxai/catalogue/model.py#L31)

<a id="region"></a>

### REG · Region Shapley

Split each exact region value equally over pixels belonging to that region. [Python](../src/cxai/catalogue/rules.py#L155)

<a id="region-replacement-map"></a>

### RPL · Region replacement allocation

Replace each region with reference pixels. Allocate each target over regions in proportion to detector drops or absolute attribution changes, uniformly within a region. With include_insertion, also count the response to inserting the region into the reference. A nonzero target requires a nonzero response. [Python](../src/cxai/catalogue/spatial.py#L233)

<a id="relative-magnitude"></a>

### REL · Relative magnitude

Normalize absolute contributions across concepts; return zero at zero mass. [Python](../src/cxai/catalogue/rules.py#L48)

<a id="relevance-from-attribution"></a>

### rΦ · Relevance from attribution

Apply the relevance activation to the attribution for the given concept representation. [Python](../src/cxai/catalogue/model.py#L25)

<a id="relmap"></a>

### MAG · Magnitude allocation

Distribute each concept’s relevance in proportion to absolute pixel contributions. A zero field with zero relevance receives a zero allocation. [Python](../src/cxai/catalogue/spatial.py#L198)

<a id="replacement-relevance"></a>

### REP · Change under latent replacement

Zero each named coordinate with the auxiliary state held at its observed value. Read each logit change with the bounded magnitude rule. [Python](../src/cxai/catalogue/tokens.py#L35)

<a id="replicate"></a>

### REP · Response on the native position grid

Read the response of concept i at each input position in signal order. [Python](../src/cxai/catalogue/positions.py#L15)

<a id="rescale-native"></a>

### ATAN · Bounded native activation

Apply 1/2 + arctan(t)/π to the native scalar score t of one block. The rescaling is strictly increasing in exact arithmetic. [Python](../src/cxai/catalogue/rules.py#L256)

<a id="rmse"></a>

### RMSE · Root mean square error

Root mean squared Euclidean distance across the supplied observations. [Python](../src/cxai/catalogue/empirical.py#L11)

<a id="rule-relevance"></a>

### DCR · Gated literal truth

Collect gated truth degrees, one per literal. [Python](../src/cxai/catalogue/detectors.py#L59)

<a id="saturating-presence"></a>

### SAT · Saturating nonnegative response

Map a nonnegative response to one minus its exponential survival. [Python](../src/cxai/catalogue/rules.py#L14)

<a id="scale-concept"></a>

### SCALE · Allocation over a token response

Distribute each signed or bounded target in proportion to its nonnegative token weights. [Python](../src/cxai/catalogue/tokens.py#L45)

<a id="segment-probe"></a>

### SEG · Thresholded channel segmentation probe

Logistic readout of thresholded feature channels at each cell. [Python](../src/cxai/catalogue/detectors.py#L138)

<a id="sensitivity-magnitude"></a>

### MAG · Magnitude of directional sensitivity

Bound the inner product of latent score and probe gradients. [Python](../src/cxai/catalogue/rules.py#L55)

<a id="shapley"></a>

### SH · Baseline Shapley

Exact Shapley allocation to concept blocks along the last axis. [Python](../src/cxai/catalogue/rules.py#L123)

<a id="shapley-allocation"></a>

### SH · Exact coalition allocation

Average marginal contributions over predecessor sets with permutation weights. [Python](../src/cxai/catalogue/rules.py#L97)

<a id="sigmoid"></a>

### SIG · Sigmoid activation

Read estimated concept presence from its logit. [Python](../src/cxai/catalogue/channels.py#L24)

<a id="sigmoid-gate"></a>

### GATE · Shared sigmoid gate

Apply the shared affine scorer to a pair of concept embeddings. [Python](../src/cxai/catalogue/detectors.py#L23)

<a id="signed-sum"></a>

### SIGN · Signed input contributions

Retain the signed contributions already indexed by input position and concept. [Python](../src/cxai/catalogue/channels.py#L53)

<a id="similarity-ae"></a>

### SIM · Thresholded normalized similarities

Threshold cosine similarities, L2-normalize retained scores and apply a fitted decoder. [Python](../src/cxai/catalogue/dictionaries.py#L198)

<a id="smoothgrad"></a>

### SG · Concept SmoothGrad

Average gradients at the supplied draws of centered Gaussian noise. [Python](../src/cxai/catalogue/rules.py#L171)

<a id="sobol"></a>

### SOB · Total Sobol indices

Jansen estimate with two independent samples of concept masks, one per row. [Python](../src/cxai/catalogue/rules.py#L179)

<a id="sparseae"></a>

### SAE · Rectified sparse autoencoder

Rectify affine analysis coefficients and synthesize with a fitted affine decoder. [Python](../src/cxai/catalogue/dictionaries.py#L106)

<a id="spatial-cap"></a>

### CAP · Capped spatial sum

Sum bounded pixel allocations per concept and cap at one. [Python](../src/cxai/catalogue/spatial.py#L215)

<a id="spatial-last"></a>

### LAST · Final position response

Read the final position, such as the last token or the designated node in signal order. [Python](../src/cxai/catalogue/positions.py#L21)

<a id="spatial-max"></a>

### MAX · Mask occurrence

Take the strongest field response over the selected positions. [Python](../src/cxai/catalogue/spatial.py#L221)

<a id="spatial-mean"></a>

### MEAN · Mask coverage

Take the mean of a binary mask to report the fraction of marked pixels. [Python](../src/cxai/catalogue/spatial.py#L227)

<a id="spatial-sum"></a>

### SUM · Spatial sum

Sum pixel contributions separately for each concept. [Python](../src/cxai/catalogue/spatial.py#L209)

<a id="stored-presence"></a>

### PRES · Stored truth degree

Read the truth degree appended to an embedding. [Python](../src/cxai/catalogue/detectors.py#L35)

<a id="subspace"></a>

### SUB · Projection onto a direct summand

Oblique components in the supplied column bases plus the orthogonal residual. [Python](../src/cxai/catalogue/dictionaries.py#L58)

<a id="suffix-head"></a>

### SUF · Model suffix

Evaluate the original model from the selected latent state to its selected score. [Python](../src/cxai/catalogue/vector.py#L15)

<a id="support-scores"></a>

### SUPP · Allocation on a singleton support

Place each concept term on the designated (last) node in localization order. [Python](../src/cxai/catalogue/cluster.py#L69)

<a id="topk-ae"></a>

### TOP · Top-k sparse autoencoder

Keep the largest positive coefficients at each position. [Python](../src/cxai/catalogue/dictionaries.py#L137)

<a id="total-variation"></a>

### TV · Mean total variation

Empirical mean of half the L1 distance between categorical distributions. [Python](../src/cxai/catalogue/empirical.py#L44)

<a id="transfer"></a>

### TR · Transfer of cell contributions

Divide each latent cell’s signed contribution equally among its assigned input pixels. Summing over the pixels preserves the contribution. [Python](../src/cxai/catalogue/spatial.py#L174)

<a id="union"></a>

### UNION · Union of segment supports

Take the union along the first (segment) axis. [Python](../src/cxai/catalogue/rules.py#L250)
