#!/usr/bin/env python3
"""CLI entrypoint for harvesting trace logs and ledger rows into the research matrix CSV."""

from fused_stress.harvest import cli_main

if __name__ == "__main__":
    cli_main()
