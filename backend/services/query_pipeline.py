import re
from config import settings

# --- scoring helper for retrieval fusion ---
def _score_retrieval(result_dict, query_text: str) -> float:
    """
    Assign a simple quality score to a cached_answer_with_path() result.
    Heuristics:
      +1 if there are any sources
      +len(sources)*0.1
      +len(retrieval_path)*0.05
      +0.5 if every content token from query appears at least once in answer (loose check)
    """
    import re as _re
    answer = result_dict.get("answer")
    sources = result_dict.get("sources") or []
    retrieval_path = result_dict.get("retrieval_path") or []
    score = 0.0
    if sources:
        score += 1.0 + 0.1 * len(sources)
    if retrieval_path:
        score += 0.05 * len(retrieval_path)
    toks = [t for t in _re.findall(r"[a-zA-Z]+", (query_text or "").lower())
            if t not in {"the","a","an","in","for","to","of","and","or","at","on","vs","is","are","what","how","can","do","does"}]
    if toks:
        ans_low = (answer or "").lower()
        hits = sum(1 for t in set(toks) if t in ans_low)
        if hits == len(set(toks)):
            score += 0.5
    return score

# simple external-link detector for calendar/deadline queries ===
_CALENDAR_LINK = "https://www.unh.edu/registrar/registration-resources/calendars-important-deadlines"
_CALENDAR_KEYWORDS = {
    "academic calendar", "calendar", "important dates", "important deadlines",
    "deadlines", "deadline", "add/drop", "add drop", "drop deadline", "withdraw deadline",
    "registration deadline", "semester start", "semester end", "term start", "term end",
    "holiday", "break", "vacation", "last day to add", "last day to drop"
}

# --- clarifier backoff rules (retrieval-only enrichments) ---
_CLARIFIER_RULES = {
    "failing": "failing grade",
    "probation": "academic probation status",
    "dismissal": "academic dismissal policy",
    "add/drop": "add/drop deadline",
    "add drop": "add/drop deadline",
    "overload": "overload permission",
    "leave of absence": "leave of absence policy",
    "withdrawal": "withdrawal policy",
    "registration hold": "registration hold reasons",
    "assistantship": "graduate assistantship eligibility",
    "ra ta": "RA/TA tuition waiver",
    "visa": "visa full-time enrollment requirement",
}


def _clarify_for_retrieval(original: str) -> str | None:
    """Build a slightly enriched query for retrieval only, without changing user-visible text."""
    if not original:
        return None
    text = original
    low = original.lower()
    changed = False

    for key, expansion in _CLARIFIER_RULES.items():
        if key in low and expansion.lower() not in low:
            # simple strategy: append expansion phrase for retrieval
            text = text + " " + expansion
            changed = True

    if not changed or text.strip() == original.strip():
        return None
    return text

def _maybe_calendar_link(message: str):
    q = (message or "").lower()
    if any(k in q for k in _CALENDAR_KEYWORDS):
        return (
            f"For up-to-date academic dates and deadlines, please see the Registrar’s Academic Calendar: "
            f"{_CALENDAR_LINK}"
        )
    return None


from services.intent_service import (
    LEVEL_HINT_TOKEN,
    INTENT_TEMPLATES,
    detect_intent,
    detect_program_level,
    detect_correction_or_negation,
    alias_conflicts_with_level,
    looks_like_followup,
    explicit_program_mention,
    auto_intent_from_topic
)
from services.qa_service import cached_answer_with_path
from utils.course_utils import detect_course_code, COURSE_CODE_RX
from utils.program_utils import match_program_alias
from services.query_transform_service import transform_query


def process_question_for_retrieval(
    incoming_message,
    session=None,
    prev_intent=None,
    prev_program_level=None,
    prev_program_alias=None,
    prev_course_code=None,
    prev_last_question=None,
    prev_last_answer=None,
    prev_last_retrieval_path=None
):
    # session or a fake session
    sess = session or {}
    sess.setdefault("intent", prev_intent)
    sess.setdefault("program_level", prev_program_level)
    sess.setdefault("program_alias", prev_program_alias)
    sess.setdefault("course_code", prev_course_code)
    sess.setdefault("last_question", prev_last_question)
    sess.setdefault("last_answer", prev_last_answer)
    sess.setdefault("last_retrieval_path", prev_last_retrieval_path)

    # handle list messages
    if isinstance(incoming_message, list):
        incoming_message = " ".join(incoming_message)

    # Apply query transformation before intent detection and retrieval
    original_query = incoming_message
    user_query = incoming_message
    _transformed = transform_query(user_query)
    if _transformed != user_query:
        print(f"[QueryTransform] Original: {user_query} -> Transformed: {_transformed}")
    user_query = _transformed

    # clarifier backoff: if no effective rewrite happened, build a retrieval-only clarified query
    clarified_query = None
    if _transformed == original_query:
        clarified_query = _clarify_for_retrieval(original_query)

    # update session context
    new_intent = detect_intent(user_query, prev_intent=sess.get("intent"))
    new_level = detect_program_level(
        user_query,
        fallback=sess.get("program_level") or "unknown"
    )
    match = match_program_alias(user_query)
    new_alias = match or sess.get("program_alias")

    corr = detect_correction_or_negation(user_query)
    if corr.get("negated_level"):
        neg = corr["negated_level"]
        if sess.get("program_level") == neg:
            new_level = "unknown"
            new_alias = None
    if corr.get("new_level"):
        new_level = corr["new_level"]
    if any(corr.values()):
        if sess.get("last_question"):
            user_query = sess.get("last_question")

    try:
        if new_alias and isinstance(new_alias, dict) and new_level and new_level != "unknown":
            if alias_conflicts_with_level(new_alias, new_level):
                level_hint = LEVEL_HINT_TOKEN.get(new_level, "")
                hinted_message = user_query + (f" {level_hint}" if level_hint else "")
                rematch = match_program_alias(hinted_message)
                new_alias = rematch if rematch else None
    except Exception:
        pass

    if isinstance(new_alias, dict) and new_alias.get("title"):
        new_alias = {
            "title": (new_alias["title"].split(" - ")[0] or new_alias["title"]).strip(),
            "url": new_alias.get("url", ""),
        }

    is_followup = looks_like_followup(user_query) or any(corr.values())
    base_topic = user_query
    if is_followup and sess.get("last_question"):
        base_topic = sess.get("last_question")

    try:
        explicit_prog = explicit_program_mention(user_query)

        if is_followup and sess.get("program_alias") and not explicit_prog:
            new_alias = sess.get("program_alias")
        elif match:
            new_alias = match
        else:
            new_alias = sess.get("program_alias") if explicit_prog else None
    except Exception:
        pass

    if not new_intent:
        inferred = auto_intent_from_topic(base_topic)
        if inferred:
            new_intent = inferred
        elif sess.get("intent"):
            new_intent = sess.get("intent")

    detected_course = detect_course_code(base_topic)
    if not detected_course and (sess.get("intent") == "course_info"):
        if re.search(r"\bwhat about\b", user_query, re.I) or COURSE_CODE_RX.search(user_query.upper()):
            detected_course = detect_course_code(user_query)

    # session updates
    session_updates = dict(
        intent=new_intent,
        program_level=new_level,
        program_alias=new_alias,
        course_code=detected_course,
        last_question=base_topic,
    )

    scoped_message = base_topic
    alias_url = None
    if new_alias and isinstance(new_alias, dict):
        alias_url = new_alias.get("url")

    # --- calendar quick link fallback (before retrieval) ---
    calendar_msg = _maybe_calendar_link(incoming_message)
    if calendar_msg:
        return dict(
            answer=calendar_msg,
            sources=[],
            retrieval_path=[],
            session_updates=session_updates,
            context=None,
            intent=None,
            program_level=new_level,
            program_alias=new_alias,
            course_code=None,
            scoped_message=scoped_message,
        )

    # --- retrieval (single or dual) ---
    if getattr(settings, "RETRIEVAL_USE_DUAL_QUERY", False):
        # Run original (pre-transform) and rewritten (post-transform)
        ans_a, src_a, path_a, ctx_a = cached_answer_with_path(
            original_query, alias_url=alias_url, intent_key=None, course_norm=None
        )
        ans_b, src_b, path_b, ctx_b = cached_answer_with_path(
            user_query, alias_url=alias_url, intent_key=None, course_norm=None
        )

        candidates = []
        res_a = dict(answer=ans_a, sources=src_a, retrieval_path=path_a, context=ctx_a)
        res_b = dict(answer=ans_b, sources=src_b, retrieval_path=path_b, context=ctx_b)
        candidates.append((res_a, original_query))
        candidates.append((res_b, user_query))

        # Optional third candidate: clarified original query (retrieval-only enrichment)
        if clarified_query and clarified_query not in {original_query, user_query}:
            ans_c, src_c, path_c, ctx_c = cached_answer_with_path(
                clarified_query, alias_url=alias_url, intent_key=None, course_norm=None
            )
            res_c = dict(answer=ans_c, sources=src_c, retrieval_path=path_c, context=ctx_c)
            candidates.append((res_c, clarified_query))

        best_score = float("-inf")
        chosen = None
        chosen_query = original_query
        for res, q in candidates:
            score = _score_retrieval(res, q)
            if score > best_score:
                best_score = score
                chosen = res
                chosen_query = q
    else:
        # Single-query mode: prefer a clarified query if we have one, otherwise use transformed query
        effective_query = clarified_query or user_query
        ans_b, src_b, path_b, ctx_b = cached_answer_with_path(
            effective_query, alias_url=alias_url, intent_key=None, course_norm=None
        )
        chosen = dict(answer=ans_b, sources=src_b, retrieval_path=path_b, context=ctx_b)
        chosen_query = effective_query

    return dict(
        answer=chosen["answer"],
        sources=chosen["sources"],
        retrieval_path=chosen["retrieval_path"],
        session_updates=session_updates,
        context=chosen["context"],
        intent=None,
        program_level=new_level,
        program_alias=new_alias,
        course_code=None,
        scoped_message=scoped_message,
    )