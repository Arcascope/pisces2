# Gemini Assistant Context & Rules

## Operational Rules
1. **Do NOT Execute Python Scripts:** Do not attempt to run python scripts (e.g., `python script.py`, `pytest`, etc.) using the `run_shell_command` tool. The local environment requires a specific setup that the agent cannot replicate reliably.
2. **Suggest Commands:** Instead of executing, explicitly generate and display the command that needs to be run. The user will execute it manually.
