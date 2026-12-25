# Runbook: Packet Loss & Socket Errors

## Symptoms
- Logs reporting `connection reset`, `socket timeout`, `broken pipe`, `ECONNREFUSED`, or retries.
- Elevated network retransmission or socket error metrics.
- Trace spans failing intermittently with transport errors.

## Investigation Steps
1. Locate the deepest service pair showing transport or socket errors in traces and logs.
2. Distinguish packet loss/socket exhaustion (file descriptors, ephemeral ports) from application exceptions.
3. Review connection pool limits, keep-alive settings, and network policy changes.

## Safe Suggested Action
Recommend inspecting socket limits, restarting degraded pods, or reverting network changes after human approval.
