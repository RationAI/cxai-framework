"""ClassifSAE at the fitted inference decomposition."""

from typing import Annotated, TypeAlias

from torch import Tensor

from cxai.catalogue.definitions import OnInputs, realization
from cxai.catalogue.positions import identity_readout
from cxai.catalogue.rules import detector_ig
from cxai.catalogue.vector import Suffix
from cxai.methods._parts import product
from cxai.realization import Realization

X: TypeAlias = Annotated[tuple[str, ...], "nonempty sequence of tokens"]
Z: TypeAlias = Annotated[
    tuple[Tensor, Tensor], "selected token vector plus surrounding token states"
]
Y: TypeAlias = Annotated[Tensor, "selected class logit, scalar ()"]
V: TypeAlias = Annotated[Tensor, "selected rectified coefficient"]
W: TypeAlias = Annotated[
    Tensor, "product of k blocks on the final axis (selected rectified coefficient)"
]


class ClassifSAE(Realization[X, Z, Y, W]):
    def __init__(self, h, head, dictionary, *, embeddings=None, selected_state=None):
        self.dictionary = dictionary
        if (embeddings is None) != (selected_state is None):
            raise ValueError(
                "supply both embeddings and a differentiable selected state"
            )

        @realization(detector_ig)
        def localize(x, i):
            values = embeddings(x)

            def score(v):
                return dictionary.probe(selected_state(v), i)

            return detector_ig(score, values, values.new_zeros(values.shape)).sum(-1)

        probe = OnInputs(dictionary.probe, lambda z, i: (z[0], i))
        super().__init__(
            **product(
                h,
                Suffix(head),
                len(dictionary.analysis),
                pi=probe,
                **({"native_localization": localize} if embeddings is not None else {}),
                native_activation=identity_readout,
            )
        )
