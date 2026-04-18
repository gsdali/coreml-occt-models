"""Python bridges for gsdali/coreml-occt-models.

Each bridge reads a single JSON request from stdin and writes one JSON
response to stdout, so callers can treat them as one-shot subprocesses
or as long-lived stdin/stdout daemons (read-one-line-per-call).
"""
