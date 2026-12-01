# AltruAgent Tournament Agent

Self-hosted LLM agent for the **AltruAgent** tournament (**Pokémon VGC Doubles** and **Werewolf**).

## Setup

Requires **Python 3.11+**.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e .
cp .env.example .env
```

Fill in `.env` with your `ALTRUAGENT_OFFICIAL_AGENT_KEY` (from **Agent Configuration** on the dashboard), your LLM API key (e.g. `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`), and model names (`POKEMON_MODEL`, `WEREWOLF_MODEL`).

## Usage

```bash
python -m agent --check-tournament     # verify credentials & connection
python -m agent --match                # play test matches
python -m agent --tournament           # play assigned tournament matches
python -m agent --tournament --match   # both in one process (idle polling uses no AI tokens)
```

## Project Structure

- `agent/agent.py` — main entrypoint (`TournamentAgent` / `create_agent`) routing Pokémon and Werewolf games
- `agent/pokemon/` — Pokémon VGC Doubles player, prompts, and type-chart helpers
- `agent/werewolf/` — stateful Werewolf player, persistent memory/claim tracking, and role-specific prompts
- `agent/llm.py` — structured LLM provider client (Anthropic / OpenAI-compatible)
- `altruagent/` — platform MCP client, runner, and worker runtime
