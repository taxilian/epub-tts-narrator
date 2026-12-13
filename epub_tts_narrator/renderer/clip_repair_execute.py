from copy import deepcopy
import os
from pathlib import Path
import tempfile
import uuid

from .assembly import normalize_clip
from .audio_naming import speech_take_filename, validate_audio_filename
from .common import digest, file_hash, read_json, regular_file, write_json
from .stored_audio import audio_files, audio_hash, audio_present, locate, regular_audio, store_quietly
from .generation_failures import drama3_truncation
from .clip_repair_contract import approved, confirm_part, logical_text
from .clip_repair_performance import project_plan_performance, repair_traits
from .clip_repair_state import ClipRecoveryUnavailable
from .performance_runtime import verification_options
from .quality import text_confirmation_unavailable, validate_audio, validation_key
from .render_backlog import begin_attempt_ticket
from .retry_budget import generation_attempts
from .speech_recovery import _concatenate


def execute_plan(session, generate, verifier, config, *, budget, episode, reserve, notify=print):
    from .interrupts import stop_if_requested
    state, request, directory = session.state, session.request, session.path.parent
    if state['phase'] in {'failed', 'rejected'}:
        return None
    plan = approved(request, state['audit'])
    try:
        projected_performance = project_plan_performance(request, plan)
    except ValueError:
        state.update(phase='rejected', error_code='invalid_control_projection')
        session.save()
        return None
    maximum = config.get('verification', {}).get('max_resolution_attempts', 12)
    if 'attempt' not in state:
        state.update(attempt=max(generation_attempts(directory), default=0) + 1, phase='executing')
        state['parts'] = [{'part': part, 'starts': 0} for part in plan['parts']]
        session.save()
    attempt = state['attempt']
    candidate_path = directory / f'attempt-{attempt:03d}.json'
    target = directory / speech_take_filename(request, attempt)
    key = validation_key(logical_text(request), verifier, config['quality'], purpose='speech',
                         **verification_options(request))
    base = {'request': request, 'request_hash': digest(request), 'attempt': attempt,
            'seed': request.get('base_seed', config['render']['seed']), 'validation_key': key}
    if candidate_path.exists():
        previous = read_json(regular_file(candidate_path))
        if previous.get('audio_file') is not None:
            target = directory / validate_audio_filename(previous['audio_file'], suffix='.wav')
        if (previous.get('audio_file') is not None and previous.get('report', {}).get('reasons')
                not in (['generation_incomplete'], ['verification_pending'])):
            from .exhaustion_selection import validate_record
            validate_record(previous)
            if (previous.get('request_hash') != digest(request)
                    or previous.get('engine_metadata', {}).get('clip_repair', {}).get('audit') != state['audit']
                    or previous.get('audio_sha256') != state.get('joined_sha256')
                    or audio_hash(target) != previous['audio_sha256']):
                raise ValueError('Completed clip repair candidate changed')
            state['phase'] = 'evaluated'
            session.save()
            # A finished repair is republished only if it still passes the
            # gate: it may have been verified under an older check.
            from .acceptance_gate import refusal
            if previous['report'].get('passed') is True and refusal(previous, directory) is None:
                write_json(directory / 'accepted.json', previous)
                return target, previous
            return None
    if not candidate_path.exists():
        write_json(candidate_path, {**base, 'audio_file': None, 'audio_sha256': None,
                                   'engine_metadata': {}, 'report': {'passed': False, 'reasons': ['generation_incomplete']}})
    # Direct clip-repair candidate parts are fresh synthesis: one batch
    # reservation covers the sequential part generations, is charged as each
    # raw candidate materializes, and releases at the joined primary ASR.
    attempt_ticket = begin_attempt_ticket(True)
    charged = 0
    try:
        folder = directory / 'clip-repair-parts'
        if folder.is_symlink():
            raise ValueError('Clip repair parts must not use symlinks')
        folder.mkdir(exist_ok=True)
        for number, saved in enumerate(state['parts'], 1):
            part = plan['parts'][number - 1]
            performance = projected_performance[number - 1]
            if saved['part'] != part:
                raise ValueError('Pending clip repair part changed')
            if 'audio_sha256' in saved:
                if audio_hash(folder / saved['audio_file']) != saved['audio_sha256']:
                    raise ValueError('Completed clip repair part changed')
                confirm_part(request, part, saved['metadata'], performance=performance)
                continue
            if 'raw_sha256' not in saved:
                part_reserve = reserve + sum('raw_sha256' not in pending for pending in state['parts'][number:])
                for part_start in range(config['render']['max_attempts']):
                    stop_if_requested()
                    claimed = budget.claim(directory, digest(request), maximum, episode=episode,
                                           episode_maximum=maximum, episode_reserve=part_reserve)
                    if claimed is None:
                        state.update(phase='failed', error_code='shared_budget_exhausted')
                        session.save()
                        notify(f'  Clip repair part {number}/{len(state["parts"])} cannot start: '
                               f'{budget.episode_started(episode)}/{maximum} shared starts used, '
                               f'{part_reserve} reserved for unfinished parts.')
                        return None
                    if part_start:
                        notify(f'  Clip repair part {number}/{len(state["parts"])}: retrying truncated model output '
                               'with a fresh seed within the shared allowance.')
                    saved['starts'] += 1
                    saved['raw_file'] = speech_take_filename(
                        request, attempt, role=f'part-{number:03d}-start-{saved["starts"]:03d}-raw')
                    session.save()
                    seed = int(digest({'request': request, 'part': number, 'start': saved['starts']})[:8], 16) % 2**32
                    try:
                        if performance is None:
                            metadata = generate(part, folder / saved['raw_file'], seed)
                        else:
                            metadata = generate(part, folder / saved['raw_file'], seed, performance=performance)
                        # Repair parts are joined; a join is never chapter history.
                        metadata = {key: value for key, value in metadata.items() if key != 'generated_codes'}
                        confirm_part(request, part, metadata, performance=performance)
                    except (OSError, RuntimeError, ValueError) as exc:
                        failure = {'passed': False, 'error_type': type(exc).__name__, 'error': str(exc)}
                        if (drama3_truncation(failure)
                                and part_start + 1 < config['render']['max_attempts']):
                            state.update(phase='executing', error_code='model_truncation',
                                         error_type=type(exc).__name__)
                            session.save()
                            continue
                        state.update(phase='failed', error_code='synthesis_or_input_failure', error_type=type(exc).__name__)
                        session.save()
                        notify(f'  Clip repair part {number}/{len(state["parts"])} generation failed '
                               f'({type(exc).__name__}) after {part_start + 1} start(s) in this invocation; '
                               'approved plan and completed parts are retained.')
                        return None
                    saved.update(metadata=metadata, raw_sha256=audio_hash(folder / saved['raw_file']))
                    session.save()
                    break
            raw = regular_audio(folder / saved['raw_file'])
            if audio_hash(raw) != saved['raw_sha256']:
                raise ValueError('Pending clip repair raw audio changed')
            if attempt_ticket is not None:
                charged += locate(raw).stat().st_size
                attempt_ticket.update_bytes(charged)
            wav = folder / speech_take_filename(request, attempt, role=f'part-{number:03d}-take')
            with tempfile.TemporaryDirectory(prefix='.normalize-part-', dir=folder) as staging:
                normalized = Path(staging) / wav.name
                normalize_clip(raw, normalized, sample_rate=config['render']['sample_rate'], ffmpeg=config['render']['ffmpeg'])
                if audio_present(wav):
                    orphan = f'{wav.stem}-orphan-{uuid.uuid4().hex}'
                    for item in audio_files(wav):
                        regular_file(item).rename(folder / (orphan + item.suffix))
                os.replace(normalized, wav)
            saved.update(audio_file=wav.name, audio_sha256=file_hash(regular_file(wav)))
            session.save()
            # Kept as exact FLAC at once (a repair that stops before its join keeps it too); the
            # engine's float output of every start of this part is read no more.
            store_quietly(wav, expected_sha256=saved['audio_sha256'])
            if not config['render'].get('keep_intermediate_audio', False):
                from .cleanup import finished_part_raws
                for item in finished_part_raws(folder, saved):
                    item.unlink(missing_ok=True)
        if 'joined_sha256' not in state:
            with tempfile.TemporaryDirectory(prefix='.clip-join-', dir=directory) as staging:
                joined = Path(staging) / target.name
                _concatenate([(folder / part['audio_file'], part) for part in state['parts']],
                             joined, config['render']['sample_rate'])
                checksum = file_hash(joined)
                if audio_present(target) and audio_hash(target) != checksum:
                    raise ValueError('Interrupted clip repair join changed')
                os.replace(joined, target)
            state['joined_sha256'] = checksum
            session.save()
        if audio_hash(target) != state['joined_sha256']:
            raise ValueError('Clip repair joined audio changed')
        if attempt_ticket is not None:
            attempt_ticket.update_bytes(locate(regular_audio(target)).stat().st_size)
        evidence = []
        for number, part in enumerate(state['parts'], 1):
            item = {key: deepcopy(part[key]) for key in ('part', 'metadata', 'audio_sha256')}
            if projected_performance[number - 1] is not None:
                item['performance'] = deepcopy(projected_performance[number - 1])
                item['traits'] = repair_traits(request)
            evidence.append(item)
        marker = {'audit': deepcopy(state['audit']), 'parts': evidence,
                  'audio_sha256': state['joined_sha256']}
        metadata = {'synthesis_text': ' '.join(part['text'] for part in plan['parts']), 'clip_repair': marker}
        pending = {**base, 'audio_file': target.name, 'audio_sha256': state['joined_sha256'], 'engine_metadata': metadata,
                   'report': {'passed': False, 'reasons': ['verification_pending']}}
        write_json(candidate_path, pending)
        # The passage's own verification options: without them a chosen
        # pronunciation is never checked (name_shape) and a misread name passes.
        report = validate_audio(target, logical_text(request), verifier, config['quality'], purpose='speech',
                                **verification_options(request))
        if text_confirmation_unavailable(report):
            raise ClipRecoveryUnavailable('Clip repair verification unavailable; completed synthesis retained')
        record = {**pending, 'report': report}
        if report.get('passed') is True:
            from .acceptance_gate import refusal, refused_report
            why = refusal(record, directory)
            if why is not None:
                record['report'] = report = refused_report(report, why)
        write_json(candidate_path, record)
        store_quietly(target, expected_sha256=record['audio_sha256'])
        for part in state['parts']:
            store_quietly(folder / part['audio_file'], expected_sha256=part['audio_sha256'])
        state['phase'] = 'evaluated'
        session.save()
        if report.get('passed') is True:
            from .take_selection import current_acceptance
            chosen = current_acceptance(directory, digest(request))
            if chosen is not None:  # A person chose a take while the repair ran: theirs is used.
                return directory / chosen['audio_file'], chosen
            write_json(directory / 'accepted.json', record)
            return target, record
        return None
    finally:
        if attempt_ticket is not None:
            attempt_ticket.release()
