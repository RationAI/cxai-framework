# Methods

Each class defines the components shared by its realizations. Expand its source
to see how the components connect. For the input, latent, output and single-block
spaces, inspect `method.X`, `.Z`, `.Y` and `.Vi` respectively. Methods that learn parameters expose a
`fit` class method. Others accept fitted components directly.

```python
from cxai import exact_reconstruction, exact_induced_recovery, exact_original_recovery
from cxai.methods import ICE, MCD, TCAV

for method in (ICE, MCD, TCAV):
    print(method.__name__, exact_reconstruction(method).value,
          exact_induced_recovery(method).value, exact_original_recovery(method).value)
```

::: cxai.methods
