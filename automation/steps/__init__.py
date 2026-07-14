"""Step executor registry for non-agent workflow actions."""

from steps import composio_step, condition, inventory, mcp_step

_EXECUTORS = {
    "composio": composio_step.execute,
    "condition": condition.execute,
    "mcp": mcp_step.execute,
    "inventory_adjust": inventory.execute,
}


def execute_step(step_type: str, config: dict, event: dict) -> dict:
    if step_type not in _EXECUTORS:
        raise ValueError(f"unknown step type: {step_type}")
    return _EXECUTORS[step_type](config, event)
