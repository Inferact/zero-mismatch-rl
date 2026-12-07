import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SKYRL = os.environ.get("Q4SWE_SKYRL")  # a SkyRL checkout, if skyrl / skyrl_gym are not installed
for p in [ROOT] + ([SKYRL, os.path.join(SKYRL, "skyrl-gym")] if SKYRL else []):
    if p not in sys.path:
        sys.path.insert(0, p)
