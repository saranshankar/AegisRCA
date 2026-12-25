# Runbook: Network Delay & Latency Propagation

## Symptoms
- Sudden jump in p95/p99 latency on an entry service without matching CPU saturation.
- Distributed traces show one specific downstream span dominating total request duration.
- Upstream callers show cascading slowness or timeout warnings.

## Investigation Steps
1. Follow the slowest child span in distributed traces to the deepest slow service.
2. Confirm the upstream caller only slowed down while waiting on the downstream call.
3. Check for injected network delay, DNS lag, or cross-zone routing changes.

## Safe Suggested Action
Recommend verifying network policies and service mesh latency rules before making changes; require human approval.
