"""Descriptive type entries from the catalogue. These are spaces, not operators."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Space:
    abbreviation: str
    meaning: str


SPACES = {
    "image-space": Space(
        "IM", "RGB image on the input grid with channel values in [0,1]"
    ),
    "masked-image-space": Space(
        "MSK", "RGB image paired with a subset of its pixel grid"
    ),
    "graph-space": Space(
        "GRAPH", "Finite graph with the features used by the chosen model"
    ),
    "text-space": Space("TXT", "Nonempty finite sequence of vocabulary tokens"),
    "vector-space": Space(
        "VEC", "Real feature vector, optionally one per latent position"
    ),
    "nonnegative-space": Space(
        "NON", "Nonnegative feature vector, optionally one per latent position"
    ),
    "probability-space": Space(
        "PROB", "Vector of concept probabilities in the unit cube"
    ),
    "auxiliary-space": Space(
        "AUX", "Product of the inspected state with retained auxiliary context"
    ),
    "logit-space": Space(
        "LOG", "Real-valued score of a selected class before normalization"
    ),
    "centered-logit": Space("CLOG", "Selected logit minus the mean over the classes"),
    "evidence-score": Space("EVD", "Nonnegative scalar class evidence"),
}
