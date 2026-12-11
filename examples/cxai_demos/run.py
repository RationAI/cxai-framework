"""Run a reviewed method on its worked input and inspect every available output."""

import argparse

from .index import VARIANTS


def main():
    cases = {case.id: case for case in VARIANTS}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=cases)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    case = cases[args.method]
    method = case.make()
    if args.extended:
        if case.extend is None:
            parser.error("this configuration has no installed extension")
        case.extend(method)
    report = method.explain(case.sample())
    for name, value in report.items():
        print(name, report.target_label(name), value)


if __name__ == "__main__":
    main()
