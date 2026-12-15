"""Inspect sources and the graph without loading any model."""
import argparse
import json

from .store import KINDS, Knowledge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="action")
    commands.add_parser("stats").add_argument("--verify", action="store_true")
    commands.add_parser("show").add_argument("ref")
    links = commands.add_parser("links")
    links.add_argument("ref")
    links.add_argument("--limit", type=int, default=30)
    links.add_argument("--offset", type=int, default=0)
    versions = commands.add_parser("versions")
    versions.add_argument("family")
    versions.add_argument("--as-of")
    search = commands.add_parser("search")
    search.add_argument("query")
    search.add_argument("--kind", dest="kinds", choices=KINDS, action="append")
    search.add_argument("--jurisdiction", dest="jurisdictions", action="append")
    search.add_argument("--family", dest="families", action="append")
    search.add_argument("--as-of")
    search.add_argument("--limit", type=int, default=10)
    options = vars(parser.parse_args())
    action = options.pop("action")
    print(json.dumps(getattr(Knowledge(), action)(**options), indent=2))


if __name__ == "__main__":
    main()
