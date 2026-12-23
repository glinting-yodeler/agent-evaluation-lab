# Reasoning Search and Coding Agents

Two CS5326 Advanced Generative AI and Agents assignments about when additional inference-time work helps: selecting mathematical reasoning paths, and designing tool-using coding agents that verify their changes.

## PA3 · Reasoning search on GSM8K

Generated multiple candidate solutions and compared greedy decoding, self-consistency, and best-of-five selection using a step-level process reward model stand-in. The 50-problem frozen benchmark measured answer accuracy, generation and judge calls, output tokens, and time. Greedy achieved **66%**, PRM product aggregation **74%**, and self-consistency with 15 samples **76%**. The paired confidence intervals in the [PA3 report](pa3-reasoning-search/REPORT.pdf) overlap zero; this is a cost and method comparison, not evidence that PRM outperforms the stronger self-consistency baseline.

Source, tests, the 50-item evaluation set, selected aggregate metrics, and report figures are in [`pa3-reasoning-search/`](pa3-reasoning-search/). Full per-problem generation logs are omitted to keep the repository focused.

## PA4 · Coding agent and agent teams

Built a coding-agent evaluation harness with bounded file-reading and editing tools, an MCP tool bridge, verification, task routing, and a team configuration. Compared interfaces and ablated the verification gate across repeated code-repair tasks. In the reported runs, verified solves increased from **19/30 to 23/30**, while unsupported claims of completion fell from **10/30 to 0/30**. The gate consumed more tokens. See the [PA4 report](pa4-coding-agents/report.pdf) for the task-level uncertainty and limitations.

Source, the submission adapter, aggregate results and audit sheet are in [`pa4-coding-agents/`](pa4-coding-agents/). Detailed agent transcripts are omitted; the published results are a documented sample rather than a production reliability guarantee.

## Reproduction notes

Both assignments use Python and external LLM services; review each adapter and its report before running it. Supply your own model endpoint and credentials through environment variables. No credentials or hosted-model access are included. PA3's results are tied to a frozen 50-problem sample, and PA4's to the tasks and repeated attempts documented in its report.
