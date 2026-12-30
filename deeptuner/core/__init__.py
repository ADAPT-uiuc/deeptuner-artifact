"""System registry, executor interface, and system registration."""
from .registry import registry, SystemRegistry, SystemDescriptor, register_system
from .executors import ExecutionResult, ProgramExecutor, _run_and_capture
