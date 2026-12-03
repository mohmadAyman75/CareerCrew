"""
core/  —  SHARED runtime code that every agent uses.

    env.py      load the project's .env file once
    llm.py      the one place any agent talks to Groq (errors, model builder, structured_call)
    events.py   one line for the UI timeline
    prompts.py  read an agent's prompts/*.md files

Rule: agents/<name>/ holds only that agent's own logic. Anything two agents need lives here
(runtime code) or in tools/ (deterministic tools).
"""
