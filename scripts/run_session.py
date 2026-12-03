"""
run_session.py  —  run one full session with the real agents in the terminal (owner: Member 1).

Every agent calls Groq, so GROQ_API_KEY must be in .env (copy .env.example).
The Supervisor's questions are answered automatically; interview answers are a canned
text, or typed by you with --interactive (type "stop" to end the interview).
At the end the latest tailored CV is saved as .docx (and .pdf if LibreOffice is installed)
in run.output_dir, with the contact header added back locally: contact data never reaches an LLM.
Defaults (CV, job post, interactive, output): configs/settings.yaml -> run. The flags override them.

Run it from the project root:
    python -m scripts.run_session
    python -m scripts.run_session --interactive
    python -m scripts.run_session --cv my_cv.pdf --job my_job.txt
    python -m scripts.run_session --out data/private/output --no-pdf
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

from agents.profile.agent import ProfileExtractionError
from agents.profile.tools import strip_contact
from agents.writer.agent import WriterOutputError
from config import ROOT, load_settings
from core.llm import LLMConfigurationError, LLMError, require_groq_key
from graph.builder import build_graph
from graph.session import answer_question, get_session_state, start_session
from schemas.resume import TailoredResume
from tools.docx_export import contact_meta, convert_docx_to_pdf, generate_resume_docx
from tools.document_parser import load_cv, load_job
from tools.pii import ContactBlock

# The answer this script gives to each Supervisor question
AUTO_ANSWERS = {
    "fix_input": {"stop": True},       # we cannot invent a new CV, so we stop
    "not_a_job": {"stop": True},
    "unclear_cv": {"confirmed": True},
    "low_fit": {"continue": True},
    "approve": {"approved": True},
}
INTERVIEW_KINDS = ("interview_answer", "interview_follow_up")
contact_header = contact_meta   # the docx header fields; lives in tools/docx_export.py
AUTO_INTERVIEW_ANSWER = (
    "In my last project I built this with Python, tested it on real data, "
    "and improved the result step by step."
)


def interview_answer(interactive: bool) -> dict:
    if not interactive:
        return {"answer": AUTO_INTERVIEW_ANSWER}
    text = ""
    while not text.strip():
        text = input("  your answer (one line, or 'stop')> ")
    return {"stop": True} if text.strip().lower() == "stop" else {"answer": text}


def export_draft(draft: TailoredResume, contact: ContactBlock, output_dir: Path, pdf: bool,
                 stamp: str | None = None) -> list[Path]:
    """Save the tailored CV as .docx (+ .pdf). A missing LibreOffice only skips the PDF."""
    stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    docx_path = generate_resume_docx(draft, output_dir / f"tailored_cv_{stamp}.docx",
                                     profile_meta=contact_header(contact))
    saved = [docx_path]
    if pdf:
        try:
            saved.append(convert_docx_to_pdf(docx_path))
        except (FileNotFoundError, RuntimeError) as error:
            print(f"  (PDF skipped: {str(error).splitlines()[0]})")
    return saved


def run(args: argparse.Namespace) -> None:
    graph = build_graph()
    session_id = "demo-session"

    # The contact block (name, email, phone, links) stays here: it never reaches an LLM.
    # It is only added back to the exported file, on this machine.
    cv_text, contact = strip_contact(load_cv(args.cv))
    question = start_session(graph, session_id, cv_text, load_job(args.job))
    while question is not None:
        kind = question["kind"]
        print(f"\n  QUESTION ({kind}): {question['text']}")
        if kind in INTERVIEW_KINDS:
            answer = interview_answer(args.interactive)
        else:
            answer = AUTO_ANSWERS[kind]
        if not args.interactive or kind not in INTERVIEW_KINDS:
            print(f"  ANSWER: {answer}")
        question = answer_question(graph, session_id, answer)

    state = get_session_state(graph, session_id)
    print("\nTimeline:")
    for number, line in enumerate(state["events"], start=1):
        print(f"  {number:>2}. [{line['agent']:<10}] {line['message']}")

    print("\nResult:")
    print(f"  fit score : {state.get('fit_score')}")
    print(f"  rounds    : {state.get('round')}")
    print(f"  approved  : {state.get('approved', False)}")
    print(f"  stopped   : {state.get('stopped', False)}")
    interview = state.get("interview") or []
    print(f"  interview : {sum(t.score is not None for t in interview)}/{len(interview)} answers scored")

    draft = state.get("draft")
    if draft is None:
        print("  tailored CV: none (the session ended before the Writer ran)")
        return
    critique = state.get("critique") or state.get("last_critique")
    score = f", Match Score {critique.match_score:.0f}" if critique else ""
    status = "approved" if state.get("approved") else "NOT approved"
    print(f"  tailored CV ({status}, version {draft.version}{score}):")
    for path in export_draft(draft, contact, args.out, args.pdf):
        print(f"    {path}")


def main() -> None:
    # LLM text may contain characters a Windows console code page cannot print (e.g. U+2011)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    defaults = load_settings("run")
    parser = argparse.ArgumentParser(description="Run one CareerCrew session with the real agents.")
    parser.add_argument("--cv", default=defaults["cv_path"])
    parser.add_argument("--job", default=defaults["job_path"])
    parser.add_argument("--interactive", action="store_true", default=defaults["interactive_interview"],
                        help="type the interview answers yourself")
    parser.add_argument("--out", type=Path, default=ROOT / defaults["output_dir"],
                        help="folder for the tailored CV (.docx/.pdf)")
    parser.add_argument("--pdf", action=argparse.BooleanOptionalAction, default=defaults["export_pdf"],
                        help="also convert the CV to PDF with LibreOffice (--no-pdf to skip)")
    args = parser.parse_args()

    try:
        require_groq_key()
    except LLMConfigurationError as error:
        raise SystemExit(f"ERROR: {error}") from None

    try:
        run(args)
    except (LLMError, ProfileExtractionError, WriterOutputError) as error:
        raise SystemExit(
            f"ERROR: {type(error).__name__}: {error}\n"
            "Check that GROQ_API_KEY is valid (https://console.groq.com/keys)."
        ) from None


if __name__ == "__main__":
    main()
