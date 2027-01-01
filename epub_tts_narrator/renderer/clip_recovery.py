from pathlib import Path

from .common import digest
from .stored_audio import audio_exists
from .clip_repair_contract import approved, logical_text, synthesis_request
from .continuity import history_recovery
from .history_echo import candidate_echo
from .clip_repair_execute import execute_plan
from .clip_repair_state import ClipRepairState, ClipRecoveryUnavailable
from .exhaustion_candidates import retained_candidates, same_span
from .exhaustion_selection import NoUsableTake, select_retained
from .retry_budget import SpeechRetryBudget


def _repair_resumable(directory, state):
    """Whether a saved clip repair still has work that must resume first."""
    phase = state.get('phase')
    if phase in {'rejected', 'evaluated'}:
        return False
    if phase != 'failed':
        return True
    folder = Path(directory) / 'clip-repair-parts'
    for part in state.get('parts') or []:
        if not isinstance(part, dict):
            continue
        for file_key in ('raw_file', 'audio_file'):
            name = part.get(file_key)
            if isinstance(name, str) and audio_exists(folder / name):
                return True
    return False


def _saved_failure_report(directory, request):
    """Return the latest saved failed report for this exact request, if any."""
    failures = []
    from .take_selection import attempt_records
    for _, _, record in attempt_records(directory):
        actual = record.get('request')
        if (not isinstance(actual, dict) or not same_span(request, actual)
                or record.get('request_hash') != digest(actual)
                or not isinstance(record.get('report'), dict)
                or record['report'].get('passed') is not False):
            continue
        failures.append(record)
    if not failures:
        return None
    latest = max(failures, key=lambda record: record.get('attempt', 0))
    return latest['report']


def _chosen(directory, request):
    """``(audio, record)`` of a take chosen for this passage while it rendered, or None."""
    from .take_selection import current_acceptance
    record = current_acceptance(directory, digest(request))
    return None if record is None else (Path(directory) / record['audio_file'], record)


def run(ordinary, text, generate, directory, request, verifier, config, *, generate_plan_part=None, **options):
    from .workflow import SpeechVerificationFailed, VerificationUnavailable
    resolver = getattr(verifier, 'speech_resolver', None)
    client = getattr(resolver, 'clip_recovery_client', None)
    actual = synthesis_request(request)
    bound = (actual.get('chunk', {}).get('spoken_text') == text
             and bool(actual.get('voice_asset_hash') or actual.get('voice_assets')))
    enabled = (client is not None and options.get('purpose', 'speech') == 'speech'
               and bound
               and request.get('kind') in {'speech', 'speech_recovery_part', 'paragraph_speech'})
    directory = Path(directory)
    if enabled:
        from .speech_recovery import _directory
        directory = _directory(directory)
    accepted = directory / 'accepted.json'
    selector = directory / 'exhaustion-selection.json'
    repair_path = directory / 'clip-repair.json'
    repair_session = None
    repair_pending = False
    if enabled and (repair_path.exists() or repair_path.is_symlink()):
        repair_session = ClipRepairState(directory, request, client)
        repair_pending = _repair_resumable(directory, repair_session.state)
    terminal_repair = repair_session is not None and not repair_pending
    pending = selector.exists() or selector.is_symlink() or repair_pending
    if enabled and options.get('retry_budget') is None and 'recovery' not in request:
        options['retry_budget'] = SpeechRetryBudget(retry_paragraphs=True)
    failure_report = None
    rejected = None
    if not enabled or not pending or accepted.exists() or accepted.is_symlink():
        ordinary_options = dict(options)
        if terminal_repair:
            ordinary_options['allow_resolution'] = False
        try:
            return ordinary(text, generate, directory, request, verifier, config,
                            broad_recovery=enabled and generate_plan_part is not None, **ordinary_options)
        except SpeechVerificationFailed as exc:
            chosen = _chosen(directory, request)
            if chosen is not None:
                return chosen
            if not enabled or exc.request != request or exc.report.get('resolution_action') == 'split':
                raise
            failure_report, rejected = exc.report, exc
    notify = options.get('notify', print)
    chosen = _chosen(directory, request)
    if chosen is None and options.get('purpose', 'speech') == 'speech':
        # A resumed repair or best-effort choice: a take a person marked good comes first.
        from .take_review import use_judged_good
        judged = use_judged_good(directory, digest(request))
        if judged is not None:
            notify(f"  Using take {judged.get('attempt')}, which you marked good.")
            chosen = (directory / judged['audio_file'], judged)
    if chosen is not None:
        return chosen
    resume_approved = repair_session is not None and (
        repair_session.state['phase'] in {'approved', 'executing', 'evaluated'}
        or (repair_session.state['phase'] == 'failed'
            and repair_session.state.get('error_code') in
            {'synthesis_or_input_failure', 'shared_budget_exhausted'}))
    try:
        if (not selector.exists() and not selector.is_symlink() and generate_plan_part is not None
                and (options.get('allow_resolution', True) or resume_approved)):
            session = repair_session or ClipRepairState(directory, request, client)
            budget = options['retry_budget']
            episode = options.get('resolution_episode') or request.get('parent_request_hash', digest(request))
            maximum = config.get('verification', {}).get('max_resolution_attempts', 12)
            reserve = options.get('episode_reserve', 0)
            candidates = retained_candidates(directory, request)
            failures = [item['summary'] for item in candidates]
            if not failures and failure_report:
                failures = [{'original_report': failure_report}]
            plan = session.prepare(failures, maximum - budget.episode_started(episode) - reserve)
            if (plan is None and session.state['phase'] == 'failed'
                    and session.state.get('error_code') in
                    {'synthesis_or_input_failure', 'shared_budget_exhausted'}):
                session.state['phase'] = 'approved'
                session.save()
                plan = approved(request, session.state['audit'])
            if plan is not None or session.state['phase'] == 'evaluated':
                notify('  Restoring the completed clip repair.' if session.state['phase'] == 'evaluated'
                       else '  Executing a clip-local repair approved by two independent reviewers.')
                # Repair parts hear what the passage's ordinary takes would
                # (history_plan), except that parts of a line that echoed its
                # history keep only the reference voice: the parts' texts differ,
                # so the echo ladder's rungs do not apply to them.
                expected = logical_text(request)
                from .history_plan import for_request
                mode = for_request(directory, digest(request), expected, request, ladder=False)[0]
                if mode is None and any(candidate_echo(item['record'], expected) for item in candidates):
                    mode = 'none'
                with history_recovery(mode):
                    result = execute_plan(session, generate_plan_part, verifier, config,
                                          budget=budget, episode=episode, reserve=reserve, notify=notify)
                if result is not None:
                    return result
        notify('  Selecting the best physically usable full-clip take under the best-effort exhaustion policy.')
        failure_context = failure_report if failure_report is not None else _saved_failure_report(directory, request)
        try:
            return select_or_filter(directory, request, client, failure_context, text, verifier, config,
                                    notify=notify)
        except NoUsableTake:
            if rejected is not None and 'recovery' in request:
                # A sentence split's joined take nothing may publish is a rejected
                # join: its caller returns to new whole takes rather than stopping.
                raise rejected
            budget = options.get('retry_budget')
            if budget is None or budget.started(directory, digest(request)):
                raise
        # Nothing saved may be published and this run has made no take of the
        # passage yet (a resumed repair or choice came first): a retry must
        # try again, not repeat the same refusal.
        notify('  No saved take may be published; making new takes before giving up.')
        try:
            return ordinary(text, generate, directory, request, verifier, config, **options)
        except SpeechVerificationFailed as exc:
            chosen = _chosen(directory, request)
            if chosen is not None:
                return chosen
            if exc.request != request or exc.report.get('resolution_action') == 'split':
                raise
            failure_context = exc.report
        return select_or_filter(directory, request, client, failure_context, text, verifier, config,
                                notify=notify)
    except ClipRecoveryUnavailable as exc:
        raise VerificationUnavailable(str(exc)) from exc


def select_or_filter(directory, request, client, failure_context, text, verifier, config, *, notify):
    """The exhaustion chooser's take, else the faintest tonal take filtered when its words verify.

    Filtering is tried when every usable take carried the tone, or the takes
    without it all misread a chosen name, a number or the opening label, or skip words. Tonal takes were never heard (the
    tone is rejected before recognition), so they may say the name right.
    """
    try:
        return select_retained(directory, request, client, failure_report=failure_context)
    except ValueError as exc:
        if ('steady high-pitched tone' not in str(exc)
                and 'misread a name whose pronunciation you chose' not in str(exc)
                and 'No usable retained take says every number' not in str(exc)):
            raise
        from .steady_tone import filtered_fallback
        result = filtered_fallback(directory, request, text, verifier, config, notify=notify)
        if result is None:
            raise
        return result
