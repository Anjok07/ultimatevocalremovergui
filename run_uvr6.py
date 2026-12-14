#!/usr/bin/env python3
"""Launch Ultimate Vocal Remover 6.

    python run_uvr6.py [--models-dir DIR] [--user-data-dir DIR] [--debug] [files...]
"""
import sys

from uvr6.app import main

if __name__ == "__main__":
    if getattr(sys, "frozen", False):
        from multiprocessing import freeze_support

        freeze_support()
    sys.exit(main())
