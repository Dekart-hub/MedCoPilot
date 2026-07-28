"""Normalise generated claim text into clinical-record voice.

A SOAP note records findings, not who uttered them: the chart says "Crackles in
the right lower lobe", never "Doctor notes crackles in the right lower lobe".
The speaker is already carried structurally — every claim cites the dialogue
turn it rests on, and that citation names the speaker — so an attribution
prefix in the text is both redundant and wrong for the register.

The prompts ask for this voice directly, but a 4B model complies only most of
the time, so this module is the deterministic net underneath them. It is
strictly a *prefix* stripper: it removes a leading "<speaker> <reporting verb>"
frame and leaves the clinical content alone, so a claim that legitimately
mentions a person mid-sentence ("Mother reports the child refuses fluids" as a
quoted history) is untouched once the leading frame is gone.
"""

import re

__all__ = ["strip_speaker_attribution"]

# Who the frame can be about. "Clinician"/"Provider" appear because dialogue
# fixtures label the doctor that way, and the model echoes the label it saw.
_SUBJECT = r"(?:the\s+)?(?:patient|pt|doctor|clinician|physician|provider|nurse)"

# Reporting verbs that introduce, rather than state, a finding. Deliberately
# excludes clinical verbs like "denies" or "reports no", which carry meaning a
# chart must keep ("Patient denies chest pain" is a real negative finding).
_VERB = (
    r"(?:reports?|reported|states?|stated|says?|said|describes?|described"
    r"|notes?|noted|observes?|observed|documents?|documented|mentions?|mentioned"
    r"|indicates?|indicated|confirms?|confirmed|adds?|added|explains?|explained"
    r"|complains?\s+of|presents?\s+with|presented\s+with|is\s+experiencing"
    r"|assesses?(?:\s+the\s+patient)?(?:\s+with)?|assessed(?:\s+with)?"
    r"|diagnoses?(?:\s+the\s+patient)?(?:\s+with)?|diagnosed(?:\s+with)?"
    r"|orders?|ordered|prescribes?|prescribed|recommends?|recommended"
    r"|advises?|advised|plans?(?:\s+to)?|planned(?:\s+to)?|instructs?|instructed"
    r"|starts?|started|initiates?|initiated|will\s+start|will\s+order)"
)

_ATTRIBUTION = re.compile(rf"^\s*{_SUBJECT}\s+{_VERB}\b\s*", re.IGNORECASE)

# "Doctor orders the patient to rest" -> after the verb frame a dangling object
# is left behind; drop it so the claim reads "Rest", not "The patient to rest".
_DANGLING_OBJECT = re.compile(rf"^{_SUBJECT}\s+to\s+", re.IGNORECASE)

# A leading article reads wrong once the frame is gone ("Doctor orders a chest
# X-ray" -> "A chest X-ray"), so drop it. Kept separate from _ATTRIBUTION so it
# only ever applies to text that actually had a frame stripped.
_LEADING_ARTICLE = re.compile(r"^(?:a|an|the)\s+", re.IGNORECASE)

_THAT = re.compile(r"^that\s+", re.IGNORECASE)

# "Doctor notes patient's temperature is 38.6" -> the possessive survives the
# frame and still reads as narration; the chart just says "Temperature is 38.6".
_POSSESSIVE = re.compile(r"^(?:the\s+)?patient(?:'s|s')\s+", re.IGNORECASE)


def strip_speaker_attribution(text: str) -> str:
    """Return ``text`` with any leading speaker-attribution frame removed.

    Returns the input unchanged when it carries no frame, and never returns an
    empty string — a claim that is *only* an attribution keeps its original
    text rather than vanishing, since dropping it would lose the citation.
    """
    stripped = text.strip()
    match = _ATTRIBUTION.match(stripped)
    if match is None:
        return stripped

    remainder = stripped[match.end() :].lstrip()
    remainder = _THAT.sub("", remainder, count=1)
    remainder = _DANGLING_OBJECT.sub("", remainder, count=1)
    remainder = _POSSESSIVE.sub("", remainder, count=1)
    remainder = _LEADING_ARTICLE.sub("", remainder, count=1)
    remainder = remainder.strip()
    # Punctuation alone is not content: "Patient reports." must keep its original
    # text rather than collapse to ".".
    if not any(character.isalnum() for character in remainder):
        return stripped
    return remainder[0].upper() + remainder[1:]
