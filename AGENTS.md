# Repository Agent Instructions (`cellgemma-experiments`)

## Mandatory Pre-Prompt Roadmap Check

1. **Read `ROADMAP.md` first:** Before executing any user prompt in this repository, read [ROADMAP.md](./ROADMAP.md) to check the **Active Phase**, **Immediate Next Step**, **Non-Negotiable Constraints**, and **Experiment Ledger**.
2. **Default continuation behavior:** If the user gives an open-ended prompt (e.g. "continue", "next step", "keep going"), execute the **Immediate Next Step** in `ROADMAP.md` directly without asking unnecessary questions, stopping only at Go/No-Go gates, ambiguous design choices, or destructive actions.
3. **Guardrails:** If a requested change conflicts with any constraint in `ROADMAP.md` (such as `benchmarks/PROTOCOL.md` zero-leakage rules, Modal profile `ananimm052`, or the no-push policy), flag the conflict clearly before proceeding.
4. **Update `ROADMAP.md` after work:** Whenever you complete a checklist item, advance a phase, or run a benchmark evaluation, update the **Current Status**, phase checkboxes, and **Experiment Ledger** in `ROADMAP.md` before finishing your turn.
