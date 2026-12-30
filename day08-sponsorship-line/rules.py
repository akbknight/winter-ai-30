"""What a job posting says about sponsoring a work visa, from a list of phrases.

  python rules.py examples/posting.txt

Three answers:
  no        the job won't sponsor a visa now or later, or it needs U.S. citizenship, a green card, U.S.-person
            status under export rules (ITAR or EAR), or a security clearance (holding one or being able to get one)
  yes       the posting says sponsorship is available or possible for this job, or lists it as a benefit
  not said  anything else, including "must be authorized to work in the U.S." with nothing about sponsorship,
            equal opportunity lines that list citizenship status, and E-Verify notices
"""
import json
import re
import sys

MOST = 12000  # the same cut as day 7: past this, the first and last 6,000 characters

# Any line that might be about the right to work. A posting with none of these says nothing.
NET = re.compile(r"sponsor|visa\b|\bh-?1-?b\b|immigra|work(ing)? authori[sz]|employment authori[sz]|authori[sz]ed to work|"
                 r"eligible to work|eligibility to work|right to work|legally (?:able|permitted|allowed) to work|green card|"
                 r"permanent resident|citizen|clearance|\bOPT\b|\bCPT\b|e-?verify|u\.?s\.? persons?\b|itar\b|export[- ]control", re.I)
# The stronger half of the net: words that talk about sponsorship itself.
STRONG = re.compile(r"sponsor|visa\b|\bh-?1-?b\b|immigra", re.I)

NOT = r"(?:not|unable|cannot|can't|can not|won't|will not|do not|does not|don't|doesn't|no longer|never|isn't|aren't)"
NOT_ONLY = r"(?!\s+(?:obligated|required|necessarily|guarantee\w*))"  # "may but is not obligated to sponsor" leaves the door open
SPONSOR = r"(?<![-\w])sponsor"  # leaves out "company-sponsored health insurance" and the like
CLEAR = (r"(?:security|secret|ts/?sci|top[- ]secret|government|federal|dod|doe|public trust|active|interim)\s+(?:level\s+)?clearance"
         r"|\bts/?sci\b|\btop[- ]secret\b")
NO = [
    re.compile(NOT + NOT_ONLY + r"\b[^.;\n]{0,90}" + SPONSOR, re.I),                       # "we are unable to sponsor", "will not provide sponsorship"
    re.compile(r"\bno\b[^.;\n]{0,25}\b(?:visa |immigration )?sponsorship", re.I),         # "no visa sponsorship"
    re.compile(r"without\b[^.;\n]{0,70}\b(?:sponsorship|sponsor)\b", re.I),               # "authorized to work without sponsorship"
    re.compile(r"sponsorship\b[^.;\n]{0,60}\b(?:(?:is|are) not" + NOT_ONLY + r"|not (?:be )?(?:available|offered|provided|possible|supported|considered|eligible)"
               r"|unavailable)", re.I),                                                     # "candidates needing sponsorship will not be considered"
    re.compile(r"sponsorship\s*(?:available|offered|provided)?\s*[:?]\s*no\b", re.I),     # "Visa sponsorship: No"
    re.compile(r"(?:must|required to|need to|should|only)\b[^.;\n]{0,40}\b(?:be|hold|have|possess)\b[^.;\n]{0,30}"
               r"(?:u\.?s\.? citizen|united states citizen|u\.?s\.? citizenship|united states citizenship|green card|permanent resident)", re.I),
    re.compile(r"(?:u\.?s\.?|united states) citizenship (?:is )?(?:required|a requirement)", re.I),
    re.compile(r"(?:requires?|required|must|ability to (?:obtain|get|hold)|able to (?:obtain|get|hold)|eligib\w*|willing\w* to obtain|"
               r"obtain and maintain|active|current|existing|possess|hold)\b[^.;\n]{0,60}(?:" + CLEAR + ")", re.I),
    re.compile(r"\bu\.?s\.? persons?\b[^.;\n]{0,80}\b(?:itar|export|ear\b)|\b(?:itar|export[- ]control)[^.;\n]{0,120}\bu\.?s\.? persons?\b", re.I),
    re.compile(r"export[- ]controlled[^\n]{0,200}\bwithout\b[^\n]{0,60}licens", re.I),   # access to export-controlled data without a licence
]
# "Must be a U.S. citizen, permanent resident or otherwise authorized to work" lets visa holders in, so it isn't a no.
OR_ELSE = re.compile(r"otherwise (?:legally )?(?:authori[sz]ed|eligible)|\bor (?:be )?(?:legally )?authori[sz]ed|\bor (?:have|hold)[^.;\n]{0,30}authori[sz]ation|"
                     r"\bor (?:a |an )?(?:valid )?(?:work|employment) (?:visa|authori[sz]ation)|\bor (?:any )?other (?:work )?(?:visa|status)", re.I)
CITIZEN_RULES = (5, 6)  # the two rules above that ask for citizenship or a green card
CLEARANCE_RULE = 7
# A clearance listed as nice to have is not a requirement.
PREFERRED = re.compile(r"preferred|a plus|\bplus\b|nice to have|bonus|desired|desirable|ideally|preferably|an advantage", re.I)
# A question to the applicant ("Will you now or in the future require sponsorship?") is not an offer.
ASKS = re.compile(r"\?\s*$|\b(?:you|candidates?|applicants?)\b[^.;\n]{0,30}\b(?:need|needs|needing|require|requires|required|requiring)\b"
                  r"[^.;\n]{0,30}\bsponsor", re.I)
# A yes has to be about visas or hiring someone: "will be hired by a fiscally sponsored project" is not an offer, and neither
# are the event sponsorships a marketing job "will" manage.
VISA = re.compile(r"visa|h-?1-?b|immigra|work (?:authori[sz]|permit)|employment (?:authori[sz]|based)|green card|\bopt\b|\bcpt\b|o-1|"
                  r"foreign national|international (?:candidates|applicants|students)|work-related|"
                  r"sponsor\w*\s+(?:\w+\s+){0,3}(?:candidates?|applicants?|employees?|individuals?|hires?)\b|"
                  r"sponsor\w*\b[^.;\n]{0,30}\bfor (?:this|the) (?:role|position|job|opportunity)|sponsorship for employment|employment sponsorship", re.I)

YES = [
    re.compile(r"(?:will|can|could|may|able to|happy to|open to|willing to|plan to)\b[^.;\n]{0,40}" + SPONSOR, re.I),
    re.compile(r"sponsorship\b[^.;\n]{0,30}\b(?:is |may be |will be |can be )?(?:available|offered|provided|possible|considered|supported)", re.I),
    re.compile(r"\bsponsors? (?:visas|h-?1-?b|work visas)\b|\bh-?1-?b (?:transfers?|sponsorship)\b|case[- ]by[- ]case", re.I),
    re.compile(r"(?:benefits?|perks?|we offer|offers?|includ\w*)\b[^\n]{0,200}\bvisa sponsorship", re.I),  # "Benefits (... visa sponsorship)"
]
SAYS_YES = re.compile(r"sponsorship\s*(?:available|offered|provided)?\s*[:?]\s*yes\b", re.I)  # "Visa sponsorship: Yes" needs nothing else

# "U.S." has periods that would end a sentence early ("the required U.S. Government security clearance"), so it is
# read as "US", unless it ends the sentence: at the end of a line, or before a word that starts most sentences.
US_DOTS = re.compile(r"\bU\.\s?S\.(?:\s?A\.)?", re.I)
ENDS = re.compile(r"[ \t]*(?:\n|$)|\s+(?:We|You|Your|Our|The|This|All|Applicants|Candidates|Please|If|At|Sponsorship|Unfortunately|Currently|Note)\b")


def tidy(text: str) -> str:
    text = US_DOTS.sub(lambda m: "US." if ENDS.match(text, m.end()) else "US", text)
    return re.sub(r"\bi\.e\.", "ie", re.sub(r"\be\.g\.", "eg", text, flags=re.I), flags=re.I)


def cut(text: str) -> str:
    return text if len(text) <= MOST else text[:MOST // 2] + "\n...\n" + text[-MOST // 2:]


def page(post: dict) -> str:
    """What every method reads: the title, the location line and the text."""
    return f"{post.get('title') or ''}\n{post.get('location') or ''}\n\n{cut(post.get('text') or '')}"


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(\"])|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def passages(text: str) -> list[str]:
    """The sentences the net catches, each once, in order."""
    seen, out = set(), []
    for s in sentences(tidy(cut(text))):
        if NET.search(s) and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def stance(post: dict) -> tuple[str, str]:
    """The answer and the sentence that decided it. A "no" anywhere wins over a "yes": postings that offer
    sponsorship for some jobs often say which ones they won't."""
    found = passages(page(post))
    for s in found:
        for i, r in enumerate(NO):
            if r.search(s) and not (i in CITIZEN_RULES and OR_ELSE.search(s)) and not (i == CLEARANCE_RULE and PREFERRED.search(s)):
                return "no", s
    for s in found:
        if SAYS_YES.search(s) or (any(r.search(s) for r in YES) and VISA.search(s) and not ASKS.search(s)):
            return "yes", s
    return "not said", ""


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    text = open(sys.argv[1], encoding="utf-8").read()
    title, _, rest = text.partition("\n")
    answer, why = stance({"title": title, "location": "", "text": rest})
    print(json.dumps({"stance": answer, "quote": why}, ensure_ascii=False))
