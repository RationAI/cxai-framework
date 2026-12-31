"""Run a reviewed method on its worked input and inspect every available output."""

import argparse

from cxai_demos.datasets import text
from cxai_demos.datasets.vehicles import CLASSES
from cxai_demos.report import explain

from .index import VARIANTS


def main():
    cases = {case.id: case for case in VARIANTS}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=cases)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--image-class", choices=CLASSES)
    parser.add_argument("--text-target", choices=text.TARGETS)
    parser.add_argument("--prefix", choices=text.dataset())
    args = parser.parse_args()
    case = cases[args.method]
    if args.image_class:
        if case.domain != "vehicles":
            parser.error("--image-class requires a vehicle image method")
        case = case.for_image_class(args.image_class)
    if args.text_target or args.prefix:
        if case.domain != "text":
            parser.error("--text-target and --prefix require a text method")
        case = case.for_text(args.text_target or text.TARGETS[0], args.prefix or "into")
    method = case.make()
    if args.extended:
        if case.extend is None:
            parser.error("this configuration has no installed extension")
        method = case.extend(method)
    report = explain(method, case.sample())
    for name, value in report.items():
        print(name, value)


if __name__ == "__main__":
    main()
