# Runbook: Disk I/O Pressure

## Symptoms
- Spike in disk usage, disk write latency, or I/O wait metrics.
- Slow persistence queries, write timeouts, or queue backpressure.
- Logs showing `No space left on device`, slow fsync, or storage timeouts.

## Investigation Steps
1. Check disk throughput and latency metrics for stateful services and caches.
2. Trace slow downstream spans pointing to storage or database services.
3. Inspect logs for write failures or disk quota warnings.

## Safe Suggested Action
Recommend log rotation, expanding storage, or throttling batch writes after human approval.
