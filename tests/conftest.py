"""
Configuration pytest : ajoute la racine du projet au sys.path afin que
`import src.metrics_face` fonctionne sans installation.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
