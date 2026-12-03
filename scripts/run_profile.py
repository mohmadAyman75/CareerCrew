"""
run_profile.py  —  run ONLY the Profile agent on a CV (owner: Member 2).

Run it from the project root:
    python -m scripts.run_profile --parse-only --show-text     # no LLM, no key: see what the agent would send
    python -m scripts.run_profile --fake                       # whole agent with a canned model answer
    python -m scripts.run_profile                              # REAL run on Groq (needs GROQ_API_KEY in .env)
    python -m scripts.run_profile --cv my_cv.pdf --json out_profile.json

The default CV is the team's synthetic sample. For a real CV keep the file in data/private/.
"""

import argparse
import json
import logging
import os

from agents.profile.chunking import plan_chunks
from agents.profile.tools import detect_sections, strip_contact
from tools.document_parser import load_cv


def show_parse(raw_text: str, show_text: bool) -> str:
    cv_text, contact = strip_contact(raw_text)
    print(f"raw text       : {len(raw_text)} characters")
    print(f"contact removed: name={'yes' if contact.name else 'no'} emails={len(contact.emails)} "
          f"phones={len(contact.phones)} links={len(contact.links)} "
          f"address={'yes' if contact.address else 'no'} sensitive_lines={contact.removed_sensitive}")
    sections = detect_sections(cv_text)
    print("sections       :", [(s.kind, len(s.body)) for s in sections])
    chunks = plan_chunks(sections)
    print(f"LLM calls      : {len(chunks)} -> {[[p.kind for p in c.parts] for c in chunks]}")
    if show_text:
        print("\n----- text that WOULD go to the LLM (check: no name, email or phone) -----")
        print(cv_text)
        print("---------------------------------------------------------------------------")
    return cv_text


def install_fake_model() -> None:
    """Canned answer = the team's profile fixture (only meaningful for the sample CV)."""
    from agents.profile import llm_client
    from tests.profile.test_profile_integration import model_answer

    llm_client.structured_call = lambda schema, system, user: model_answer()


def show_result(result: dict) -> None:
    profile, event = result["profile"], result["events"][0]
    print(f"\nevent          : {event['status']} | {event['message']}")
    print(f"event data     : {json.dumps(event['data'], ensure_ascii=False)}")
    print(f"\nheadline       : {profile.headline}")
    print(f"summary        : {(profile.summary or '')[:100]}")
    for exp in profile.experiences:
        print(f"  {exp.id:<6} {exp.title} @ {exp.organization}  [{exp.start} -> {exp.end}]  bullets={len(exp.bullets)}")
    for proj in profile.projects:
        print(f"  {proj.id:<6} PROJECT {proj.title} ({proj.organization or '-'})  bullets={len(proj.bullets)}")
        if proj.tech_stack:
            print(f"         tech : {', '.join(proj.tech_stack)}")
        for link in proj.links:
            print(f"         link : {link}")
    for edu in profile.education:
        print(f"  {edu.id:<6} {edu.degree} @ {edu.institution}  [{edu.start} -> {edu.end}]")
    mapped = sum(1 for s in profile.skills if s.esco_id)
    print(f"skills         : {len(profile.skills)} ({mapped} mapped)")
    groups: dict[str, list[str]] = {}
    for skill in profile.skills:
        groups.setdefault(skill.category or "(no category)", []).append(skill.raw)
    for category, names in groups.items():
        print(f"  {category}: {', '.join(names)}")
    print("certifications :")
    for cert in profile.certifications:
        print(f"  {cert.name} | {cert.issuer or '-'} | {cert.date or '-'}")
    print(f"parse_confidence: {profile.parse_confidence}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Profile agent on one CV.")
    parser.add_argument("--cv", default="data/samples/synthetic_cv_01.pdf")
    parser.add_argument("--parse-only", action="store_true", help="stop before the LLM")
    parser.add_argument("--fake", action="store_true", help="canned model answer (sample CV only)")
    parser.add_argument("--json", help="write the profile to this JSON file")
    parser.add_argument("--show-text", action="store_true", help="print the text sent to the LLM")
    args = parser.parse_args()

    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "WARNING"), format="%(levelname)s %(name)s %(message)s")

    raw_text = load_cv(args.cv)
    cv_text = show_parse(raw_text, args.show_text)
    if args.parse_only:
        return

    if args.fake:
        install_fake_model()
    from agents.profile.agent import ProfileExtractionError, run
    from agents.profile.llm_client import LLMConfigurationError

    try:
        # raw text on purpose: the agent strips the contact block itself
        result = run({"session_id": "profile-cli", "cv_text": raw_text})
    except LLMConfigurationError as error:
        raise SystemExit(f"ERROR: {error}\nTip: --parse-only and --fake work without a key.") from None
    except ProfileExtractionError as error:
        raise SystemExit(f"ERROR: {error}") from None
    show_result(result)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as file:
            json.dump(result["profile"].model_dump(), file, indent=2, ensure_ascii=False)
        print(f"\nprofile written to {args.json}")


if __name__ == "__main__":
    main()
