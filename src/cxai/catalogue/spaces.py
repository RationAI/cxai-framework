"""Descriptive type entries from the catalogue. These are spaces, not operators."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Space:
    abbreviation: str
    meaning: str
    expression: str

    @property
    def math(self):
        return (("expression", self.expression),)


SPACES = {
    "image-space": Space(
        "IM",
        "RGB image on the input grid with channel values in [0,1]",
        expression=r"$([0,1]^3)^\Omega$",
    ),
    "masked-image-space": Space(
        "MSK",
        "RGB image paired with a subset of its pixel grid",
        expression=r"$\mathcal I\times2^\Omega$",
    ),
    "graph-space": Space(
        "GRAPH",
        "Finite graph with the features used by the chosen model",
        expression=r"$\mathfrak G$",
    ),
    "text-space": Space(
        "TXT",
        "Nonempty finite sequence of vocabulary tokens",
        expression=r"$\mathcal T^+$",
    ),
    "vector-space": Space(
        "VEC",
        "Real feature vector, optionally one per latent position",
        expression=r"$\mathbb R^d$, or $(\mathbb R^d)^G$ for $\mathrm{VEC}^G$",
    ),
    "nonnegative-space": Space(
        "NON",
        "Nonnegative feature vector, optionally one per latent position",
        expression=r"$[0,\infty)^d$, or $([0,\infty)^d)^G$ for $\mathrm{NON}^G$",
    ),
    "probability-space": Space(
        "PROB",
        "Vector of concept probabilities in the unit cube",
        expression=r"$[0,1]^k$",
    ),
    "auxiliary-space": Space(
        "AUX",
        "Product of the inspected state with retained auxiliary context",
        expression=r"$T\times\mathcal U$ for a state space $T$ and auxiliary space $\mathcal U$",
    ),
    "logit-space": Space(
        "LOG",
        "Real-valued score of a selected class before normalization",
        expression=r"$\mathbb R$",
    ),
    "centered-logit": Space(
        "CLOG",
        "Selected logit minus the mean over the classes",
        expression=r"$\mathbb R$",
    ),
    "evidence-score": Space(
        "EVD",
        "Nonnegative scalar class evidence",
        expression=r"$[0,\infty)$",
    ),
}
