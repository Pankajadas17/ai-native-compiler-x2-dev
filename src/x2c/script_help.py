"""Shared by the plain-script commands (no argparse): `x2c <command> --help` prints the script's own text and stops
before anything runs."""
import sys


def help_requested(doc):
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print((doc or "").strip())
        sys.exit(0)
