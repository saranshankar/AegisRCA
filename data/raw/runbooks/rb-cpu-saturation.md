# Runbook: CPU Saturation

## Symptoms
- Sustained CPU utilization above 85% compared to baseline.
- Elevated p99 latency and growing worker queue depth.
- Logs mentioning CPU throttling, thread pool exhaustion, or slow loops.

## Investigation Steps
1. Identify the service with the largest CPU jump relative to its baseline.
2. Check upstream callers in the dependency graph to separate the root-cause service from callers simply waiting on it.
3. Review recent deployments or config changes touching request concurrency, caching, or hot loops.

## Safe Suggested Action
Recommend scaling replicas or rolling back the suspected release only after human approval.
