# Methods

Each class defines the components shared by its realizations. Expand its source
to see how the components connect. Methods that learn parameters expose a
`fit` class method. Others accept fitted components directly.

```python
from cxai import compare, guarantees
from cxai.methods import ICE

print(guarantees(ICE))
for name, result in compare("ice", "mcd", "tcav").items():
    print(name, result.guarantees())
```

::: cxai.methods
