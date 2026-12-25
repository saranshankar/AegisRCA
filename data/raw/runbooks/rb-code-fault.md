# Runbook: Application Code Fault / Exception Spike

## Symptoms
- Stack traces, unhandled exceptions, HTTP 4xx/5xx error codes, or bad return payloads in logs and traces.
- Errors localized to one specific service operation even when CPU, memory, and network metrics look normal.

## Investigation Steps
1. Filter logs by `ERROR`/`FATAL` and inspect the earliest failing operation in the trace.
2. Check whether the service returns invalid responses or fails serialization/parsing.
3. Confirm upstream services are only propagating the downstream application error.

## Safe Suggested Action
Recommend rolling back the failing code version or disabling the faulty feature flag after human approval.
