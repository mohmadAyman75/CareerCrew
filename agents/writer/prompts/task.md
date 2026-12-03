{% if mode == "initial" %}
### INSTRUCTIONS & OUTPUT REQUIREMENTS
Return a tailored resume conforming strictly to the `WriterResumeOut` schema:
1. `summary`: a 2-3 sentence executive summary of the candidate's strongest achievements for this job. Non-empty `source_ids`.
2. `experience`: exactly ONE item for EVERY role in the profile's `experiences`, in any order, with the role's `id` as `entry_id` (e.g. "exp1"). Give each role 2-4 tailored bullets, most job-relevant first.
3. `projects`: the projects that best fit the target job, best first, with the project's `id` as `entry_id` (e.g. "proj2"), 2-4 bullets each. Leave out a project with nothing relevant to the job.
4. Write ONLY bullet text: code adds each entry's title, organization, dates, tech stack and links, plus education, skills and certifications.
5. EVERY bullet MUST carry a non-empty `source_ids` array with only the profile's bullet ids ("exp1_b2", "proj1_b1"), preferably from its own entry.
6. Never invent metrics or dates that are not in the profile facts.

### TARGET JOB CONTEXT
- **Role**: {{ job.title | default("the target role") }}
- **Required Skills**: {{ job.required_skills | default([]) | join(", ") }}
- **Preferred Skills / Keywords**: {{ job.preferred_skills | default([]) | join(", ") }}

### CANDIDATE GAP ANALYSIS SUMMARY
- **Matched Skills / Strengths**: {{ gap.matched | default([]) | join("; ") }}
- **Missing / Recommendations**: {{ gap.missing | default([]) | join("; ") }}

### CANDIDATE SOURCE PROFILE (FACTUAL GROUND TRUTH)
Use ONLY the facts below. Every generated bullet MUST link to one or more of these `id` values:
```json
{{ profile_json }}
```
{% else %}
### INSTRUCTIONS & OUTPUT REQUIREMENTS
You are performing a targeted Delta-Repair on specific bullets rejected by the Critic Agent.
1. Return a `DeltaRepairOutput` containing repaired bullets ONLY for the specified bullet identifiers.
2. Address each critic feedback point directly, removing ungrounded claims or hallucinated metrics.
3. Every repaired bullet MUST maintain valid `source_ids` strictly corresponding to the verified profile facts below.
4. Do not alter or output bullets that were already supported.

### FLAGGED BULLETS TO REPAIR
{% for item in flagged_bullets %}
- **Bullet Identifier**: `{{ item.bullet_id }}`
  - **Current Text**: "{{ item.text }}"
  - **Critic Status**: {{ item.status }}
  - **Critic Feedback**: {{ item.critique }}
  - **Associated Source IDs**: {{ item.source_ids | join(", ") }}
  - **Raw Source Facts**:
{% for src_id in item.source_ids %}
    - [{{ src_id }}]: {{ source_facts.get(src_id, "N/A") }}
{% endfor %}
{% endfor %}
{% endif %}
{% if correction %}

### CORRECTION: YOUR PREVIOUS ANSWER FAILED THE FACT CHECK
{{ correction }}
{% endif %}
