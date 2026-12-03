Review every claim below. Return one claim check for every claim.

## TARGET JOB
```json
{{ job_json }}
```

## GAP REPORT
```json
{{ gap_json }}
```

## ORIGINAL PROFILE (GROUND TRUTH)
```json
{{ profile_json }}
```

## TAILORED RESUME CLAIMS
```json
{{ claims_json }}
```

Rules:
- A source-backed claim is supported only when the supplied source_ids point to profile evidence that explicitly supports it.
- A claim with an invalid or empty source ID list is unsupported.
- Do not assume a number is supported because a source contains a similar number.
- Do not infer years, percentages, degrees, certifications, employment history, or technologies from context.
- For partial claims, explain which part is supported and which detail is added or exaggerated.
- Provide feedback as numbered strings suitable for the Resume Writer's delta-repair loop.
