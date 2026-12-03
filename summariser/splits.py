"""The development / held-out split: tune on 14 hard cases, score the other 36 once everything is frozen."""

TUNING = [
    f"SYN-00{n}"
    for n in ("1212", "1389", "0451", "0217", "0148", "0302", "0802", "0397", "0546", "1645", "0923", "0640", "0381", "0267")
]
