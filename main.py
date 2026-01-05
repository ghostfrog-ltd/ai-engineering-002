from __future__ import annotations
import os
import re
from typing import Any, Dict, Optional, Union
from pydantic import BaseModel, ConfigDict, ValidationError, EmailStr, Field
import instructor
from openai import OpenAI
from dotenv import load_dotenv

# Load environment and patch client
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
client = instructor.patch(OpenAI(api_key=api_key))

'''
Pydantic models
'''

class SendEmail(BaseModel):
    """Call this to send a welcome packet to a qualified senior candidate."""
    email: EmailStr
    candidate_name: str

class FlagReview(BaseModel):
    """Call this when a candidate is underage or lacks the required experience."""
    reason: str
    candidate_name: str

class Candidate(BaseModel):
    model_config = ConfigDict(strict=True)
    full_name: str
    age: int
    email: EmailStr
    is_senior: bool
    years_experience: int

'''
Regex Helpers
'''

# Matches experience-like "5 years", but avoids "years of age" / "years old"
YEARS_EXPERIENCE_RE = re.compile(
    r"""
    (?:
        (?:for|over|around|about)\s+            # "for 5 years", "over 5 years"
        (?P<y1>\d{1,2})\s*(?:\+?\s*)            # 5, 10, 12+
        (?:years?|yrs?)\b
        (?!\s+(?:of\s+age|old)\b)               # don't match age statements
    )
    |
    (?:
        (?P<y2>\d{1,2})\s*(?:\+?\s*)            # "5 years of experience"
        (?:years?|yrs?)\s+
        (?:of\s+)?(?:experience|exp)\b
    )
    |
    (?:
        (?P<y3>\d{1,2})\s*(?:\+?\s*)            # "5 years as a Lead Developer"
        (?:years?|yrs?)\s+as\b
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)

# Matches patterns like: "name is JOHNathan SMITH"
NAME_AFTER_CUE_RE = re.compile(
    r"(?:name\s*(?:is|:)\s*)([A-Z][A-Z']+(?:[a-z][A-Za-z']*)?)\s+([A-Z][A-Z']+(?:[a-z][A-Za-z']*)?)",
    re.IGNORECASE,
)

# Matches: "34 years of age" or "age 34"
AGE_RE = re.compile(
    r"\b(?:age(?:d)?\s*[:is-]?\s*|aged\s+|)(\d{1,3})\s*(?:years?\s*(?:of\s*age)?)\b",
    re.IGNORECASE,
)

SENIOR_HINT_RE = re.compile(
    r"\b(senior|lead|principal|staff|manager)\b",
    re.IGNORECASE,
)

'''
Functions
'''

def send_welcome_email(candidate: Candidate):
    print(f"🚀 ACTION: Sending Senior Welcome Packet to {candidate.full_name} at {candidate.email}")

def flag_for_human_review(candidate: Candidate, reason: str):
    print(f"⚠️ ACTION: Flagging {candidate.full_name}. Reason: {reason}")

def _title_case_name(first: str, last: str) -> str:
    return f"{first.strip().capitalize()} {last.strip().capitalize()}"

def extract_candidate_info(raw_blob: str) -> Dict[str, Any]:
    email: Optional[str] = None
    full_name: Optional[str] = None
    age: Optional[int] = None
    years_experience: Optional[int] = None

    # Email
    m = EMAIL_RE.search(raw_blob)
    if m:
        email = m.group(0)

    # Name
    m = NAME_AFTER_CUE_RE.search(raw_blob)
    if m:
        full_name = _title_case_name(m.group(1), m.group(2))

    # Age
    m = AGE_RE.search(raw_blob)
    if m:
        try:
            age = int(m.group(1))
        except (ValueError, TypeError):
            age = None

    # Years experience
    years = []
    for m in YEARS_EXPERIENCE_RE.finditer(raw_blob):
        y = m.group("y1") or m.group("y2") or m.group("y3")
        if y is not None:
            try:
                years.append(int(y))
            except ValueError:
                pass
    years_experience = max(years) if years else None

    # Senior inference
    is_senior = bool(SENIOR_HINT_RE.search(raw_blob)) or ("senior hire" in raw_blob.lower())

    return {
        "full_name": full_name,
        "age": age,
        "email": email,
        "years_experience": years_experience,
        "is_senior": is_senior,
    }

def get_candidate_from_raw(raw_blob: str) -> Candidate:
    structured_json = extract_candidate_info(raw_blob)

    try:
        # Attempt to validate what the Regex found
        return Candidate.model_validate(structured_json)
    except ValidationError as e:
        # Log the validation failures for the dev
        for error in e.errors():
            field = error['loc'][0]
            message = error['msg']
            print(f"Critique: The field '{field}' is invalid because: {message}")

        # Fallback to LLM for full extraction
        return client.chat.completions.create(
            model="gpt-4",
            response_model=Candidate,
            max_retries=3,
            messages=[{"role": "user", "content": raw_blob}]
        )

def process_candidate(candidate: Candidate):
    Tools = Union[SendEmail, FlagReview]

    SYSTEM_PROMPT = """
        You are a Senior Recruiter. Analyze the candidate data and select the best action.

        RULES:
        1. Use 'SendEmail' ONLY if:
           - candidate is marked as senior (is_senior=True)
           - AND has 5 or more years of experience.

        2. Use 'FlagReview' if:
           - The candidate is under 18 (Reason: "Underage").
           - The candidate is not senior or has < 5 years experience (Reason: "Junior Profile").
        """

    selected_tool = client.chat.completions.create(
        model="gpt-4o",
        response_model=Tools,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": candidate.model_dump_json()}
        ],
        temperature=0
    )
    return selected_tool

if __name__ == '__main__':
    trap_blob = """
    The applicant is young prodigy "TIMMY TURBO". 
    He started coding at 5 and has 12 years of experience. 
    He's only 17 years old though. 
    Reach him at timmy@turbo.io. 
    He is technically a 'Lead' at his current startup.
    """

    candidate = get_candidate_from_raw(trap_blob)
    selected_tool = process_candidate(candidate)

    if isinstance(selected_tool, SendEmail):
        send_welcome_email(candidate)
    elif isinstance(selected_tool, FlagReview):
        flag_for_human_review(candidate, selected_tool.reason)