"""Allow ``python -m ragkit``."""

import sys

from .cli import main

sys.exit(main())