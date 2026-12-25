# Runbook: Timeout / Bad Configuration / HTTP 500 Spike

## Symptoms
- Sharp rise in HTTP 500 or gRPC `DEADLINE_EXCEEDED` immediately after a deployment or config change.
- Upstream services report downstream timeouts despite normal CPU/memory on the downstream service.

## Investigation Steps
1. Check deployment timestamps strictly prior to the alert within the investigation window.
2. Correlate the failing gRPC/HTTP span with the first service emitting the timeout or error log.
3. Verify whether the error matches a recent timeout, retry, or environment variable change.

## Safe Suggested Action
Recommend rolling back the implicated configuration or release after human approval.
