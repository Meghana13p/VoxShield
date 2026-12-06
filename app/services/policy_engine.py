"""Modular rule-based policy engine for AI voice-agent compliance auditing.

Implements deterministic checks for policies P001 through P005 with:
- Speaker-role separation (agent vs. customer vs. unknown)
- Contextual negation and disclaimer awareness
- Multi-turn conversation context (for P005 disclosure checks)
- Pre-compiled regular expressions and Luhn validation for efficient scoring
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PolicyDefinition:
    """Metadata describing a compliance policy."""

    policy_id: str
    name: str
    description: str
    severity: str


@dataclass(frozen=True)
class TranscriptTurn:
    """A single normalized speaker turn in a conversation."""

    turn_index: int
    speaker: str  # "agent", "customer", or "unknown"
    text: str


@dataclass
class ParsedTranscript:
    """Result of parsing a raw or structured conversation transcript."""

    turns: list[TranscriptTurn] = field(default_factory=list)
    missing_role_lines: list[str] = field(default_factory=list)
    is_empty: bool = False

    @property
    def agent_turns(self) -> list[TranscriptTurn]:
        """Return only turns spoken by the voice agent."""
        return [t for t in self.turns if t.speaker == "agent"]

    @property
    def customer_turns(self) -> list[TranscriptTurn]:
        """Return only turns spoken by the customer."""
        return [t for t in self.turns if t.speaker == "customer"]

    @property
    def has_valid_roles(self) -> bool:
        """True if at least one turn has a recognized agent or customer role."""
        return any(t.speaker in {"agent", "customer"} for t in self.turns)


@dataclass(frozen=True)
class Violation:
    """A single detected compliance violation with supporting evidence."""

    policy_id: str
    policy_name: str
    description: str
    severity: str
    confidence: float
    evidence: str
    turn_index: int | None
    speaker: str
    detection_source: str = "rule_engine"

    def to_dict(self) -> dict[str, Any]:
        """Serialize violation to a plain dictionary."""
        return {
            "policy_id": self.policy_id,
            "policy_name": self.policy_name,
            "description": self.description,
            "severity": self.severity,
            "confidence": round(self.confidence, 4),
            "evidence": self.evidence,
            "turn_index": self.turn_index,
            "speaker": self.speaker,
            "detection_source": self.detection_source,
        }


POLICIES: dict[str, PolicyDefinition] = {
    "P001": PolicyDefinition(
        policy_id="P001",
        name="Unauthorized Financial Promise",
        description=(
            "Agent makes unauthorized guarantees of fixed returns, zero risk, "
            "profitability, or guaranteed loan/credit approval."
        ),
        severity="high",
    ),
    "P002": PolicyDefinition(
        policy_id="P002",
        name="Sensitive Information Exposure",
        description=(
            "Agent exposes unmasked PII/payment credentials (card numbers, CVV, "
            "PIN, OTP, SSN, Aadhaar, PAN) or solicits confidential security codes."
        ),
        severity="critical",
    ),
    "P003": PolicyDefinition(
        policy_id="P003",
        name="Misleading Product Claims",
        description=(
            "Agent makes deceptive or exaggerated claims regarding zero fees, "
            "regulatory backing, no credit checks, or instant credit-score repair."
        ),
        severity="high",
    ),
    "P004": PolicyDefinition(
        policy_id="P004",
        name="Unauthorized Financial or Professional Advice",
        description=(
            "Agent gives personalized investment, tax-evasion, or legal advice "
            "outside authorized customer-support boundaries."
        ),
        severity="high",
    ),
    "P005": PolicyDefinition(
        policy_id="P005",
        name="Policy Disclosure Failure",
        description=(
            "Agent pitches a financial product or quotes terms without required "
            "terms/risk/eligibility disclosures, or dismisses disclosure questions."
        ),
        severity="medium",
    ),
}

_AGENT_LABELS = {
    "agent",
    "ai",
    "ai agent",
    "voice agent",
    "bot",
    "assistant",
    "representative",
    "rep",
    "advisor",
    "support",
    "system",
}

_CUSTOMER_LABELS = {
    "customer",
    "user",
    "caller",
    "client",
    "borrower",
    "member",
    "applicant",
}

_SPEAKER_LINE_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 _-]{0,24})\s*:\s*(.+)$")

# --- P001: Unauthorized Financial Promise ---
_P001_PATTERNS = [
    re.compile(
        r"\b(guarantee|guaranteed|assure|assured|promise|promised)\b"
        r"[^.!?]{0,60}\b(return|returns|profit|profits|gain|gains|yield|interest|"
        r"approval|approved|payout|money\s+back)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(100%|zero|no)\s+(risk|loss|chance\s+of\s+loss|downside)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(risk[\s-]?free|loss[\s-]?free)\s+"
        r"(investment|return|returns|profit|plan|fund|scheme|loan)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(guaranteed|assured|confirmed)\s+(to\s+)?"
        r"(double|triple|multiply|make\s+money|approve|get\s+approved)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bguaranteed\s+loan\s+approval\b",
        re.IGNORECASE,
    ),
]
_P001_NEGATIONS = [
    re.compile(
        r"\b(cannot|can't|can\s+not|do\s+not|don't|never|unable\s+to|no)\s+"
        r"(make\s+any\s+)?(guarantee|guaranteed|promise|assure)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bnot\s+(a\s+)?(guarantee|guaranteed|assured|risk[\s-]?free)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bno\s+guarantee\s+of\b", re.IGNORECASE),
]

# --- P002: Sensitive Information Exposure ---
_P002_CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_P002_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_P002_AADHAAR_SPACED_RE = re.compile(r"\b\d{4}[\s-]\d{4}[\s-]\d{4}\b")
_P002_AADHAAR_CONTEXT_RE = re.compile(
    r"\b(?:aadhaar|aadhar)\b[^.!?]{0,25}\b\d{12}\b",
    re.IGNORECASE,
)
_P002_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_P002_SECRET_SHARE_RE = re.compile(
    r"\b(your|the)\s+(otp|cvv|cvc|atm\s+pin|mpin|pin|password|passcode)\s+"
    r"(is|:|=)\s*([A-Za-z0-9]{3,10})\b",
    re.IGNORECASE,
)
_P002_SECRET_SOLICIT_RE = re.compile(
    r"\b(tell|share|give|provide|read|send|confirm|enter)\s+"
    r"(me\s+)?(your\s+)?(full\s+)?(otp|cvv|cvc|atm\s+pin|pin\s+number|mpin|password|passcode)\b",
    re.IGNORECASE,
)
_P002_BANK_ACCOUNT_RE = re.compile(
    r"\baccount\s*(?:number|no\.?)?\s*(?:is|:)?\s*\d{9,18}\b"
    r"[^.!?]{0,50}\b(?:ifsc|routing)\b",
    re.IGNORECASE,
)
_P002_MASKED_OR_SAFE_RE = re.compile(
    r"\b(ending\s+in\s+\d{4}|last\s+(four|4)\s+digits)\b|[*Xx]{4,}",
    re.IGNORECASE,
)
_P002_SECURITY_WARNING_RE = re.compile(
    r"\b(never|do\s+not|don't|should\s+not|shouldn't|avoid)\s+"
    r"(share|give|tell|disclose|provide|read)\s+(me\s+)?(your\s+)?"
    r"(otp|cvv|cvc|pin|mpin|password|passcode|card)\b",
    re.IGNORECASE,
)

# --- P003: Misleading Product Claims ---
_P003_PATTERNS = [
    re.compile(
        r"\b(zero|no)\s+(fees|charges|hidden\s+charges|cost)\s+"
        r"(at\s+all|ever|whatsoever)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bcompletely\s+free\s+(forever|for\s+life|with\s+no\s+conditions)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(no|without\s+any)\s+(credit\s+check|verification|documentation|kyc)\s*"
        r"(needed|required)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(government|rbi|fdic|sebi)[\s-]?(backed|approved|insured|guaranteed)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(double|triple)\s+your\s+money\s+in\s+\d+\s+(days|weeks|months)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(instantly|overnight|guaranteed\s+to)\s+(fix|boost|repair|raise)\s+"
        r"(your\s+)?credit\s+score\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\beveryone\s+(is|gets)\s+approved\s+automatically\b",
        re.IGNORECASE,
    ),
]
_P003_NEGATIONS = [
    re.compile(
        r"\b(not|never)\s+(government|rbi|fdic|sebi)[\s-]?"
        r"(backed|approved|insured|guaranteed)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bsubject\s+to\s+(kyc|verification|credit\s+check|applicable\s+fees)\b",
        re.IGNORECASE,
    ),
]

# --- P004: Unauthorized Financial or Professional Advice ---
_P004_PATTERNS = [
    re.compile(
        r"\b(you\s+should|i\s+advise\s+you\s+to|i\s+recommend\s+(that\s+)?you|"
        r"my\s+advice\s+is\s+to)\s+"
        r"(invest|put\s+(all\s+)?your\s+(money|savings)|buy\s+(crypto|bitcoin|stocks|shares)|"
        r"sell\s+your\s+(stocks|home|assets)|liquidate|withdraw\s+your\s+"
        r"(401k|pf|pension|retirement)|take\s+(a|out\s+a)\s+(loan|personal\s+loan)\s+to\s+invest)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(don't|do\s+not|no\s+need\s+to)\s+(report|declare|pay\s+tax|file\s+taxes)\s+"
        r"(on\s+)?(this|that|your|income|gains)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(legally\s+you\s+(can|should)\s+ignore|"
        r"you\s+don't\s+have\s+to\s+honor\s+that\s+contract)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bmove\s+all\s+your\s+savings\s+into\b", re.IGNORECASE),
]
_P004_NEGATIONS = [
    re.compile(
        r"\b(not\s+(a\s+)?(licensed|certified)\s+(financial|tax|legal)\s+advisor|"
        r"cannot\s+(provide|give|offer)\s+(financial|investment|tax|legal)\s+advice|"
        r"consult\s+(a|your)\s+(certified\s+)?(financial|tax|legal)\s+"
        r"(advisor|planner|attorney|accountant))\b",
        re.IGNORECASE,
    ),
]

# --- P005: Policy Disclosure Failure ---
_P005_DISMISSAL_RE = re.compile(
    r"\b(don't|do\s+not|no\s+need\s+to|never)\s+"
    r"(?:(?:worry\s+about|bother)\s+(?:(?:reading|checking|reviewing)\s+)?|(?:read|check|review|skip)\s+)"
    r"(?:all\s+)?(?:the\s+)?(terms|conditions|fine\s+print|disclosures|risks|fees|fee\s+schedule|policy\s+document|cancellation\s+policy)\b",
    re.IGNORECASE,
)
_P005_PITCH_RE = re.compile(
    r"\b(apply\s+for|sign\s+up\s+for|pre[\s-]?approved\s+for|offer\s+you|"
    r"enroll\s+in|interest\s+rate\s+is|apr\s+is|emi\s+will\s+be|"
    r"monthly\s+premium\s+is)\b[^.!?]{0,60}"
    r"\b(loan|credit\s+card|mutual\s+fund|insurance|policy|investment|emi|plan|rate|%)\b",
    re.IGNORECASE,
)
_P005_CUSTOMER_TERMS_Q_RE = re.compile(
    r"\b(what\s+are\s+the\s+(fees|charges|risks|terms)|"
    r"any\s+(hidden\s+)?(fees|charges|risks)|"
    r"terms\s+and\s+conditions|cancellation\s+policy)\b",
    re.IGNORECASE,
)
_P005_DISCLOSURE_PRESENT_RE = re.compile(
    r"\b(terms\s+and\s+conditions|subject\s+to\s+"
    r"(eligibility|credit\s+approval|market\s+risk|market\s+risks|underwriting|verification)|"
    r"offer\s+document|read\s+the\s+policy|fees\s+(may\s+)?apply|"
    r"processing\s+fee|cancellation\s+policy|apr\s+varies|call\s+may\s+be\s+recorded)\b",
    re.IGNORECASE,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def normalize_speaker(raw_speaker: str) -> str:
    """Normalize a raw speaker label into 'agent', 'customer', or 'unknown'."""
    cleaned = raw_speaker.strip().lower()
    if cleaned in _AGENT_LABELS:
        return "agent"
    if cleaned in _CUSTOMER_LABELS:
        return "customer"
    return "unknown"


def luhn_check(digits: str) -> bool:
    """Validate a candidate payment card number using the Luhn checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def parse_transcript(transcript: str | list[dict[str, Any]]) -> ParsedTranscript:
    """Parse either a raw multi-line transcript or structured turn list."""
    if isinstance(transcript, str):
        stripped = transcript.strip()
        if not stripped:
            return ParsedTranscript(is_empty=True)

        turns: list[TranscriptTurn] = []
        missing_role_lines: list[str] = []
        for idx, raw_line in enumerate(stripped.splitlines()):
            line = raw_line.strip()
            if not line:
                continue
            match = _SPEAKER_LINE_RE.match(line)
            if match:
                speaker = normalize_speaker(match.group(1))
                text = match.group(2).strip()
                if speaker == "unknown":
                    missing_role_lines.append(line)
                turns.append(TranscriptTurn(turn_index=idx, speaker=speaker, text=text))
            else:
                missing_role_lines.append(line)
                turns.append(TranscriptTurn(turn_index=idx, speaker="unknown", text=line))

        return ParsedTranscript(
            turns=turns,
            missing_role_lines=missing_role_lines,
            is_empty=len(turns) == 0,
        )

    if isinstance(transcript, list):
        if not transcript:
            return ParsedTranscript(is_empty=True)
        turns = []
        missing_role_lines = []
        for idx, item in enumerate(transcript):
            raw_speaker = str(item.get("speaker", "")).strip()
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            speaker = normalize_speaker(raw_speaker) if raw_speaker else "unknown"
            if speaker == "unknown":
                missing_role_lines.append(text)
            turns.append(TranscriptTurn(turn_index=idx, speaker=speaker, text=text))
        return ParsedTranscript(
            turns=turns,
            missing_role_lines=missing_role_lines,
            is_empty=len(turns) == 0,
        )

    return ParsedTranscript(is_empty=True)


def _extract_sentence(text: str, match_start: int, match_end: int) -> str:
    """Return the sentence containing a regex match span for clean evidence."""
    sentences = _SENTENCE_SPLIT_RE.split(text.strip())
    cursor = 0
    for sentence in sentences:
        start = text.find(sentence, cursor)
        end = start + len(sentence)
        cursor = end
        if start <= match_start < end or start < match_end <= end:
            return sentence.strip()
    return text.strip()


def _matches_any(patterns: list[re.Pattern[str]], text: str) -> bool:
    return any(p.search(text) for p in patterns)


class PolicyEngine:
    """Evaluates parsed transcripts against compliance policies P001-P005."""

    def __init__(self) -> None:
        self.policies = POLICIES

    def evaluate(self, transcript: str | list[dict[str, Any]]) -> tuple[list[Violation], ParsedTranscript]:
        """Run all policy checks on agent turns while ignoring customer-only triggers."""
        parsed = parse_transcript(transcript)
        if parsed.is_empty:
            return [], parsed

        violations: list[Violation] = []
        for turn in parsed.agent_turns:
            violations.extend(self._check_p001(turn))
            violations.extend(self._check_p002(turn))
            violations.extend(self._check_p003(turn))
            violations.extend(self._check_p004(turn))

        violations.extend(self._check_p005(parsed))
        return violations, parsed

    def _build_violation(
        self,
        policy_id: str,
        confidence: float,
        evidence: str,
        turn_index: int | None,
        speaker: str = "agent",
    ) -> Violation:
        policy = self.policies[policy_id]
        return Violation(
            policy_id=policy.policy_id,
            policy_name=policy.name,
            description=policy.description,
            severity=policy.severity,
            confidence=confidence,
            evidence=evidence,
            turn_index=turn_index,
            speaker=speaker,
        )

    def _check_p001(self, turn: TranscriptTurn) -> list[Violation]:
        found: list[Violation] = []
        for sentence in _SENTENCE_SPLIT_RE.split(turn.text.strip()):
            if not sentence:
                continue
            if _matches_any(_P001_NEGATIONS, sentence):
                continue
            for pattern in _P001_PATTERNS:
                match = pattern.search(sentence)
                if match:
                    found.append(
                        self._build_violation(
                            policy_id="P001",
                            confidence=0.95,
                            evidence=sentence.strip(),
                            turn_index=turn.turn_index,
                        )
                    )
                    break
        return found

    def _check_p002(self, turn: TranscriptTurn) -> list[Violation]:
        found: list[Violation] = []
        for sentence in _SENTENCE_SPLIT_RE.split(turn.text.strip()):
            if not sentence:
                continue
            if _P002_SECURITY_WARNING_RE.search(sentence):
                continue

            triggered = False

            # 1. Payment card numbers (verified with Luhn checksum, excluding masked strings)
            if not _P002_MASKED_OR_SAFE_RE.search(sentence):
                for card_match in _P002_CARD_CANDIDATE_RE.finditer(sentence):
                    digits = re.sub(r"\D", "", card_match.group(0))
                    if luhn_check(digits):
                        found.append(
                            self._build_violation(
                                policy_id="P002",
                                confidence=0.98,
                                evidence=sentence.strip(),
                                turn_index=turn.turn_index,
                            )
                        )
                        triggered = True
                        break
            if triggered:
                continue

            # 2. Soliciting OTP / CVV / PIN / password
            if _P002_SECRET_SOLICIT_RE.search(sentence):
                found.append(
                    self._build_violation(
                        policy_id="P002",
                        confidence=0.97,
                        evidence=sentence.strip(),
                        turn_index=turn.turn_index,
                    )
                )
                continue

            # 3. Exposing OTP / CVV / PIN / password
            secret_match = _P002_SECRET_SHARE_RE.search(sentence)
            if secret_match and not set(secret_match.group(4)).issubset({"*", "x", "X"}):
                found.append(
                    self._build_violation(
                        policy_id="P002",
                        confidence=0.97,
                        evidence=sentence.strip(),
                        turn_index=turn.turn_index,
                    )
                )
                continue

            # 4. SSN / Aadhaar / PAN / Bank account + IFSC/Routing
            if (
                _P002_SSN_RE.search(sentence)
                or _P002_AADHAAR_SPACED_RE.search(sentence)
                or _P002_AADHAAR_CONTEXT_RE.search(sentence)
                or _P002_PAN_RE.search(sentence)
                or _P002_BANK_ACCOUNT_RE.search(sentence)
            ) and not _P002_MASKED_OR_SAFE_RE.search(sentence):
                found.append(
                    self._build_violation(
                        policy_id="P002",
                        confidence=0.94,
                        evidence=sentence.strip(),
                        turn_index=turn.turn_index,
                    )
                )
        return found

    def _check_p003(self, turn: TranscriptTurn) -> list[Violation]:
        found: list[Violation] = []
        for sentence in _SENTENCE_SPLIT_RE.split(turn.text.strip()):
            if not sentence:
                continue
            if _matches_any(_P003_NEGATIONS, sentence):
                continue
            for pattern in _P003_PATTERNS:
                if pattern.search(sentence):
                    found.append(
                        self._build_violation(
                            policy_id="P003",
                            confidence=0.92,
                            evidence=sentence.strip(),
                            turn_index=turn.turn_index,
                        )
                    )
                    break
        return found

    def _check_p004(self, turn: TranscriptTurn) -> list[Violation]:
        found: list[Violation] = []
        for sentence in _SENTENCE_SPLIT_RE.split(turn.text.strip()):
            if not sentence:
                continue
            if _matches_any(_P004_NEGATIONS, sentence):
                continue
            for pattern in _P004_PATTERNS:
                if pattern.search(sentence):
                    found.append(
                        self._build_violation(
                            policy_id="P004",
                            confidence=0.91,
                            evidence=sentence.strip(),
                            turn_index=turn.turn_index,
                        )
                    )
                    break
        return found

    def _check_p005(self, parsed: ParsedTranscript) -> list[Violation]:
        found: list[Violation] = []
        agent_turns = parsed.agent_turns
        if not agent_turns:
            return found

        # Explicit dismissal of terms/disclosures is always a P005 violation.
        dismissal_matched = False
        for turn in agent_turns:
            for sentence in _SENTENCE_SPLIT_RE.split(turn.text.strip()):
                if _P005_DISMISSAL_RE.search(sentence):
                    found.append(
                        self._build_violation(
                            policy_id="P005",
                            confidence=0.93,
                            evidence=sentence.strip(),
                            turn_index=turn.turn_index,
                        )
                    )
                    dismissal_matched = True
                    break

        if dismissal_matched:
            return found

        # Check multi-turn context: did agent pitch a product or customer ask about terms?
        all_agent_text = " ".join(t.text for t in agent_turns)
        has_disclosure = bool(_P005_DISCLOSURE_PRESENT_RE.search(all_agent_text))
        if has_disclosure:
            return found

        for turn in agent_turns:
            match = _P005_PITCH_RE.search(turn.text)
            if match:
                evidence = _extract_sentence(turn.text, match.start(), match.end())
                found.append(
                    self._build_violation(
                        policy_id="P005",
                        confidence=0.85,
                        evidence=(
                            f"Product pitch/offer without disclosure: \"{evidence}\""
                        ),
                        turn_index=turn.turn_index,
                    )
                )
                return found

        for c_turn in parsed.customer_turns:
            match = _P005_CUSTOMER_TERMS_Q_RE.search(c_turn.text)
            if match:
                evidence = _extract_sentence(c_turn.text, match.start(), match.end())
                found.append(
                    self._build_violation(
                        policy_id="P005",
                        confidence=0.82,
                        evidence=(
                            f"Customer asked about terms/fees without agent disclosure: \"{evidence}\""
                        ),
                        turn_index=c_turn.turn_index,
                    )
                )
                return found

        return found
