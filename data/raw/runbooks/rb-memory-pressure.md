# Runbook: Memory Leak / OOM Pressure

## Symptoms
- Monotonically rising memory usage or RSS relative to baseline.
- Garbage collection pauses, container restarts, or `OOMKilled` events.
- Intermittent 5xx errors or sudden latency spikes before restart.

## Investigation Steps
1. Compare memory utilization across services in the dependency subgraph.
2. Inspect logs for allocation failures, GC overhead warnings, or exit code 137.
3. Correlate memory growth timing against traffic shifts or recent code deploys.

## Safe Suggested Action
Recommend capturing a heap dump and restarting or rolling back the affected service after human approval.
