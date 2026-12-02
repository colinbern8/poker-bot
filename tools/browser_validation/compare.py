"""Compare two validate.js runs: decision parity, hidden-card checks and timings.

    python tools/browser_validation/compare.py <reference.json> <candidate.json>

Exit code 0 only if every seed's recorded play is identical in both runs and
neither run has a hidden-card violation. Each seed's play gets a SHA-256
fingerprint (of its recorded hands, with decision times masked), so a later
run can be checked against fingerprints written in docs/progress.md.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import statistics
import sys


def fingerprint(hands: list) -> str:
    return hashlib.sha256(json.dumps(hands, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def timing(label: str, run: dict) -> None:
    results = run["results"]
    decisions = [s for r in results for s in r["ai_decision_seconds"]]
    clicks = [ms for r in results for ms in r["round_trip_ms"]]
    print(f"{label}: {run['url']} ({'concurrent' if run['concurrent'] else 'sequential'} sessions)")
    print(f"  server-reported AI decision time: n={len(decisions)}, median {statistics.median(decisions):.2f} s, "
          f"p95 {percentile(decisions, 0.95):.2f} s, max {max(decisions):.2f} s")
    print(f"  click-to-next-state (browser): n={len(clicks)}, median {statistics.median(clicks):.0f} ms, "
          f"p95 {percentile(clicks, 0.95):.0f} ms, max {max(clicks):.0f} ms")
    print(f"  first page ready: {', '.join(f'{r['ready_seconds']:.1f}' for r in results)} s; "
          f"server timings: {sorted({str(r['server_timings']) for r in results})}")


def main() -> int:
    reference, candidate = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
    ref = {r["seed"]: r for r in reference["results"]}
    new = {r["seed"]: r for r in candidate["results"]}
    ok = sorted(ref) == sorted(new)
    for seed in sorted(ref):
        a, b = ref[seed], new.get(seed)
        same = b is not None and a["hands"] == b["hands"]
        violations = len(a["hidden_card_violations"]) + len(b["hidden_card_violations"] if b else [])
        ok &= same and violations == 0
        print(f"seed {seed}: identical={same}, fingerprint {fingerprint(a['hands'])[:16]}"
              f"{'' if same else ' vs ' + fingerprint(b['hands'])[:16] if b else ''}, hands {len(a['hands'])}, "
              f"AI decisions {len(a['ai_decision_seconds'])}, hidden-card checks "
              f"{a['hidden_card_checks']} + {b['hidden_card_checks'] if b else 0}, violations {violations}")
        if b is not None and not same:
            for index, (x, y) in enumerate(zip(a["hands"], b["hands"])):
                if x != y:
                    print(f"  first difference in hand {index}:")
                    for line in list(difflib.unified_diff(x["blocks"], y["blocks"], lineterm="", n=0))[:12]:
                        print("   ", line[:200])
                    break
    timing("reference", reference)
    timing("candidate", candidate)
    print("PARITY: IDENTICAL, no hidden-card violations" if ok else "PARITY: DIFFERENCES OR VIOLATIONS FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
