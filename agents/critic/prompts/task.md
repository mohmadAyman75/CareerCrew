Review every claim below. Return exactly one claim check for every claim, with its bullet_id copied exactly (do not repeat the claim text).

## TARGET JOB
```json
{{ job_json }}
```

## TAILORED RESUME CLAIMS (each with the original profile text of the sources it cites)
```json
{{ claims_json }}
```

Rules:
- `sources` is the ground truth for a claim: only the text in a claim's own `sources` can support it.
- A claim is supported only when its sources explicitly establish every fact in it.
- A claim with an empty `sources` object is unsupported.
- Do not assume a number is supported because a source contains a similar number.
- Do not infer years, percentages, degrees, certifications, employment history, or technologies from context.
- For partial claims, explain which part is supported and which detail is added or exaggerated.
- Use the target job only to judge relevance and wording, never as evidence.
- Provide feedback as numbered strings suitable for the Resume Writer's delta-repair loop.
