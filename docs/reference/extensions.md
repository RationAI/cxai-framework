# Extensions and modifications

Use `realization.extend(recipe)` to add missing components and
`realization.modify(recipe)` to replace a readout. Both return a new
realization that shares the fitted parameters.

Check a proposed change on a method class or on a fitted realization before applying it.

```python
from cxai.extensions.recipes import SigmoidActivation
from cxai.methods import TCAV

change = SigmoidActivation()
assert not change.applicable(TCAV)
assert change.applicable(TCAV, modify=True)
```

TCAV already thresholds the separator margin. Switching to a sigmoid replaces that
readout. For a fitted instance, use `soft = tcav.modify(change)`. Structural
checks do not validate calibration data or input shapes.

::: cxai.extensions.recipes
