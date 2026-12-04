"""Shared eye-state class mapping. Keep checkpoint output indices stable."""

# Index 0 = closed (Sleepy proxy); index 1 = open (Awake proxy).
# Independent of legacy CLASSES values in config.py.
CLASSES = ("Closed", "Open")
CLASS_ALIASES = {"open": "Open", "awake": "Open",
                 "closed": "Closed", "sleepy": "Closed"}
DISPLAY_LABELS = {"Open": "Awake", "Closed": "Sleepy"}
