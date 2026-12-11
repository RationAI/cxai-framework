"""Declare the origin of components added to a published method."""

from cxai.inventory import Components


class Principled(Components):
    """Components obtained by a general framework construction."""

    provenance = "principled"


class FromArchitecture(Components):
    """Components obtained from the method's model architecture."""

    provenance = "architecture"


class Chosen(Components):
    """Components fixed by choosing a rule for this instantiation."""

    provenance = "choice"


class Adapter(Components):
    """Components supplied by a general adapter in Appendix C."""

    provenance = "adapter"
