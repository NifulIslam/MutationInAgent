# AgentInject

Run these commands from this folder. Use Python 3.10 or newer.

**1. Install the tools.**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Prepare an agent.** This example uses `agent_1`:

```bash
python -m venv "dataset/reference agents/agent_1/.venv"
"dataset/reference agents/agent_1/.venv/bin/python" -m pip install -r "dataset/reference agents/agent_1/requirements.txt"
```

Set `OPENAI_API_KEY` and any credentials required by the agent privately. API calls may incur charges.

**3. Generate inputs and run the reference agent.**

```bash
python code/agentinject.py inputs "dataset/reference agents/agent_1"
python code/agentinject.py original "dataset/reference agents/agent_1"
```

**4. Write the expected-output regexes** in `dataset/reference agents/agent_1/tests/manual_regex.json`:

```json
{
  "0": "expected answer for input 0",
  "1": {"initial": "expected answer", "follow_ups": ["expected follow-up answer"]}
}
```

Include every input. Use the object format only for inputs with follow-ups.

**5. Generate mutants and check killability.**

```bash
python code/agentinject.py mutate "dataset/reference agents/agent_1" --no-llm
python code/agentinject.py evaluate "dataset/reference agents/agent_1"
python code/agentinject.py kill "dataset/reference agents/agent_1"
```

The default is 20 repeats. Results: the agent's `tests/killability.json`.

To use LLM-assisted mutations, install Ollama, pull `codellama:7b-instruct`, start its server and omit `--no-llm`.

# MuAgent

Use the same tool installation above.

**1. Prepare a faulty agent.**

```bash
python -m venv "dataset/test agents/collected data/76530058/.venv"
"dataset/test agents/collected data/76530058/.venv/bin/python" -m pip install -r "dataset/test agents/collected data/76530058/requirements.txt"
```

Install Ollama, pull `codellama:7b-instruct` and start its server for mutation generation.

**2. Generate test inputs.**

```bash
python code/muagent.py inputs "dataset/test agents/collected data/76530058" --out outputs/muagent
```

**3. Write human-reviewed expected-output regexes** in `outputs/muagent/expected_regex.json`, using the format shown above. Use the task's intended behavior to determine the answers.

**4. Run fault localization.**

```bash
python code/muagent.py evaluate "dataset/test agents/collected data/76530058" --out outputs/muagent --patterns outputs/muagent/expected_regex.json --reviewed
```

Results: `outputs/muagent/faulty_operators.csv` and `outputs/muagent/ranking.json`.

Optional: generate regex candidates with three installed Ollama models, then review them before step 4. Replace the task path and model names below:

```bash
python code/muagent.py propose "dataset/test agents/collected data/76530058" --out outputs/muagent --task task.txt --oracle-model MODEL1 --oracle-model MODEL2 --oracle-model MODEL3
```

Do not commit API keys or environment folders. Agents must provide `run(text)` trajectories and retain memory between follow-up calls.
