"""Defines a Triton backend named "cpu" that is never active. vLLM's macOS
wheel, a CPU build, uses Triton only when Triton has a backend of that name."""
