# llm-vastai-deployer

Three skills for renting GPUs on vast.ai and serving an LLM on them. Each lives in
`skills/<name>/SKILL.md`; read the one that matches the request.

| Skill | Use when |
|---|---|
| `skills/llm-sizing/SKILL.md` | Use when someone asks which GPU or how much VRAM a model needs, or what the cheapest way to serve it would be. Produces up to three sizing options and a deploy plan; live offers price the recommended configuration. |
| `skills/vastai-deploy/SKILL.md` | Use when someone wants to actually rent a GPU and get a working OpenAI-compatible endpoint. Creates a billing instance, so it always asks first. |
| `skills/vastai-manage/SKILL.md` | Use when someone wants to see what they have running, what it is costing, how to connect a client to it, or wants to tear it down. |

Everything is driven by scripts under `scripts/`. They need a Python 3.9+ interpreter and
nothing else: no pip install, no virtualenv, no `vastai` CLI, no `ssh` on the core path.

Two rules that apply no matter which skill is in use:

1. **Never state a price, a GPU availability figure, or a model's parameter or head counts
   from memory.** Run the script; those numbers come from a live API response or from the
   model's own config file.
2. **Never create or destroy a billing instance without explicit user approval,** with the
   cost shown first.
