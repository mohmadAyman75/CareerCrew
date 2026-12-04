---
title: CareerCrew
emoji: 🧭
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Tailor your CV to a job post, then practice the interview
---

# CareerCrew: multi-agent job application assistant

Upload your CV (.pdf or .docx) and paste a job post. Five LangGraph agents (running on Groq models) read your profile,
analyze the job, write a tailored CV, check every claim against your original CV, and run a mock interview.
Download the tailored CV as .docx or .pdf.

- Your contact details (name, email, phone, links) are removed before any text reaches a language model, and are added
  back only to the file you download.
- Sessions are kept in memory: they are lost when the Space restarts or sleeps.
- Free demo: a few sessions can run at once. If the server is busy, wait a minute and try again.

This file is the Space card. It is uploaded by `scripts/deploy_hf.py` from `deploy/huggingface/README.md`.
