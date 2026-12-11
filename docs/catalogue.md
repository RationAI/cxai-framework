# Catalogue of constructions

Follow an abbreviation from the [method tables](results.md) to its definition and Python implementation. MEAN and MAG have distinct entries for the different quantities they act on.

<a id="activation-from-localization"></a>

### αᵢ ∘ mᵢ · Activation from localization

Apply the chosen aggregator to the localization displayed from one representation. [Python](../src/cxai/catalogue/localization.py#L13)

<a id="affine-head"></a>

### AFF · Affine prediction head

Evaluate the selected class logit on a vector of concept logits. [Python](../src/cxai/catalogue/channels.py#L30)

<a id="allocmean"></a>

### MEAN · Mean coefficient contribution

Multiply each concept’s mean coefficient by its class weight. Adding the intercept to the resulting contributions recovers the decoded logit. [Python](../src/cxai/catalogue/spatial.py#L93)

<a id="class-term"></a>

### TERM · Affine class contribution

Multiply each named response by its weight in the selected vocabulary row. [Python](../src/cxai/catalogue/tokens.py#L36)

<a id="complete"></a>

### REF · Fixed auxiliary reference

Keep the named coordinates and fill the auxiliary branch with a fixed reference. [Python](../src/cxai/catalogue/tokens.py#L21)

<a id="concept-mask"></a>

### MASK · Coefficient mask

Bilinearly resize one field to the image grid and mark values strictly above the midpoint of its range. A constant field gives an empty mask. [Python](../src/cxai/catalogue/spatial.py#L125)

<a id="coordinate"></a>

### CP · Coordinate probe

Select the i-th concept block on the last axis. [Python](../src/cxai/catalogue/channels.py#L18)

<a id="decision"></a>

### AFF · Affine decision score

Return signed distances to concept separators oriented toward the positive examples. [Python](../src/cxai/catalogue/vector.py#L23)

<a id="fitted-decoder"></a>

### LS · Least-squares reconstruction from probes

Keep the probe bank fixed and fit the minimum-norm affine decoder on calibration states. [Python](../src/cxai/catalogue/vector.py#L77)

<a id="identity-decoder"></a>

### ID · Identity autoencoder

Retain the entire tuple of concept blocks. [Python](../src/cxai/catalogue/channels.py#L12)

<a id="identity-presence"></a>

### ID · Identity readout

Report a coordinate on its native scale. [Python](../src/cxai/catalogue/positions.py#L8)

<a id="ig"></a>

### IG · Integrated gradients

Integrate gradients along the straight path from zero by midpoint quadrature. [Python](../src/cxai/catalogue/vector.py#L100)

<a id="indicator"></a>

### THR · Strict positive decision

Read presence when the signed separator distance is strictly positive. [Python](../src/cxai/catalogue/vector.py#L51)

<a id="layer-extractor"></a>

### LAY · Latent layer

Read the selected layer of a supplied model. [Python](../src/cxai/catalogue/model.py#L14)

<a id="lrp"></a>

### LRP · Channel attribution by relevance propagation

Propagate the selected logit to the layer, then sum each channel over space. [Python](../src/cxai/catalogue/channels.py#L42)

<a id="magnitude"></a>

### MAG · Magnitude activation

Convert each signed attribution a to bounded relevance 1 − exp(−|a|). [Python](../src/cxai/catalogue/spatial.py#L183)

<a id="nearest"></a>

### NC · Nearest-centre membership

Encode by one-hot Euclidean nearest-centre assignment. Ties take the first index. [Python](../src/cxai/catalogue/cluster.py#L13)

<a id="nmf"></a>

### NMF · Nonnegative matrix factorization

With dictionary rows fixed, encode each cell by nonnegative least squares. Decode by summing the rows weighted by their coefficients. This CPU float64 implementation requires independent rows so each cell has a unique encoding. [Python](../src/cxai/catalogue/spatial.py#L25)

<a id="occlude"></a>

### OCC · Zero-reference concept occlusion

Remove each concept coordinate in turn and return the resulting decrease in score. [Python](../src/cxai/catalogue/cluster.py#L42)

<a id="pooled-head"></a>

### GAP · Pooled affine head

Mean over cells followed by the selected affine class functional. [Python](../src/cxai/catalogue/spatial.py#L73)

<a id="positive-sensitivity"></a>

### POS · Positive directional sensitivity

Test whether the original logit increases along each oriented concept direction. [Python](../src/cxai/catalogue/vector.py#L71)

<a id="reference-sum"></a>

### SUM · Sum of concept contributions with a reference score

Add the reference score to the sum of scalar concept contributions. [Python](../src/cxai/catalogue/model.py#L31)

<a id="region-replacement-map"></a>

### RPL · Region replacement allocation

Replace each region with reference pixels. Allocate each target over regions in proportion to detector drops or absolute attribution changes, uniformly within a region. A nonzero target requires a nonzero response. [Python](../src/cxai/catalogue/spatial.py#L224)

<a id="relevance-from-attribution"></a>

### rΦ · Relevance from attribution

Apply the relevance activation to the attribution for the given concept representation. [Python](../src/cxai/catalogue/model.py#L25)

<a id="relmap"></a>

### MAG · Magnitude allocation

Distribute each concept’s relevance in proportion to absolute pixel contributions. A zero field with zero relevance receives a zero allocation. [Python](../src/cxai/catalogue/spatial.py#L189)

<a id="replacement-relevance"></a>

### REP · Change under latent replacement

Zero each named coordinate with the auxiliary state held at its observed value. Read each logit change with the bounded magnitude rule. [Python](../src/cxai/catalogue/tokens.py#L42)

<a id="replicate"></a>

### REP · Response on the native position grid

Read the response of concept i at each input position in signal order. [Python](../src/cxai/catalogue/positions.py#L14)

<a id="scale-concept"></a>

### SCALE · Allocation over a token response

Distribute each signed or bounded target in proportion to its nonnegative token weights. [Python](../src/cxai/catalogue/tokens.py#L52)

<a id="sigmoid"></a>

### SIG · Sigmoid activation

Read estimated concept presence from its logit. [Python](../src/cxai/catalogue/channels.py#L24)

<a id="signed-sum"></a>

### SIGN · Signed input contributions

Retain the signed contributions already indexed by input position and concept. [Python](../src/cxai/catalogue/channels.py#L53)

<a id="spatial-cap"></a>

### CAP · Capped spatial sum

Sum bounded pixel allocations per concept and cap at one. [Python](../src/cxai/catalogue/spatial.py#L206)

<a id="spatial-last"></a>

### LAST · Final position response

Read the final position, such as the last token or the designated node in signal order. [Python](../src/cxai/catalogue/positions.py#L20)

<a id="spatial-max"></a>

### MAX · Mask occurrence

Take the strongest field response over the selected positions. [Python](../src/cxai/catalogue/spatial.py#L212)

<a id="spatial-mean"></a>

### MEAN · Mask coverage

Take the mean of a binary mask to report the fraction of marked pixels. [Python](../src/cxai/catalogue/spatial.py#L218)

<a id="spatial-sum"></a>

### SUM · Spatial sum

Sum pixel contributions separately for each concept. [Python](../src/cxai/catalogue/spatial.py#L200)

<a id="suffix-head"></a>

### SUF · Model suffix

Evaluate the original model from the selected latent state to its selected score. [Python](../src/cxai/catalogue/vector.py#L12)

<a id="support-scores"></a>

### SUPP · Allocation on a singleton support

Place each concept term on the designated (last) node in localization order. [Python](../src/cxai/catalogue/cluster.py#L55)

<a id="transfer"></a>

### TR · Transfer of cell contributions

Divide each latent cell’s signed contribution equally among its assigned input pixels. Summing over the pixels preserves the contribution. [Python](../src/cxai/catalogue/spatial.py#L141)
