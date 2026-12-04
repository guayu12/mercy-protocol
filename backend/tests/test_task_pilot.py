import asyncio
import copy
import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from core.task_pilot import (
    PilotError, TaskCommand, TaskLedger, TaskPilot, TaskSpec, digest,
    enabled, normalize, token,
)

FIXTURES = json.loads((Path(__file__).parent / 'fixtures/task_pilot/sources.json').read_text())


def spec(subjects='ABC', **overrides):
    return TaskSpec(goal='核对中文语音打断的官方资料', queries=[
        {'subject': x, 'domain': f'{x.lower()}.example', 'query': '中文语音打断'} for x in subjects
    ], **overrides)


def create(ledger, subjects='ABC', **overrides):
    response = ledger.command('session', TaskCommand(command_id='U1', action='create', spec=spec(subjects, **overrides)),
                              '只用官网，比较 A、B、C；不注册、不付费。')
    return ledger.snapshot('session', response['task_id'])


def control(ledger, task, action, command_id='U2', replacement=None):
    cmd = TaskCommand(command_id=command_id, action=action, task_id=task['task_id'],
                      expected_revision=task['revision'], expected_control_version=task['control_version'], spec=replacement)
    ledger.command('session', cmd, 'C 不用了，只看 A、B。' if action == 'amend' else action)
    return ledger.snapshot('session', task['task_id'])


def observe_all(ledger, task):
    lease = token(task)
    for i, q in enumerate(task['spec']['queries']):
        op = ledger.dispatch(lease, i)
        ledger.observe(lease, op, normalize(copy.deepcopy(FIXTURES[q['subject']]), q, op))
    return lease


async def drain(pilot):
    while pilot.jobs:
        await asyncio.gather(*list(pilot.jobs.values()))


def test_disabled_default_and_strict_contract(monkeypatch):
    monkeypatch.delenv('MERCY_TASK_PILOT', raising=False)
    assert not enabled()
    for value in ('true', 'yes', '0'):
        monkeypatch.setenv('MERCY_TASK_PILOT', value)
        assert not enabled()
    with pytest.raises(ValidationError):
        spec('A', constraints=['no_pay'])
    with pytest.raises(ValidationError):
        TaskCommand(command_id='x', action='cancel', task_id='t')
    with pytest.raises(ValidationError):
        spec('AA')
    with pytest.raises(ValidationError):
        TaskSpec(goal='x', queries=[{'subject': 'A', 'domain': 'https://a.example', 'query': 'x'}])


def test_receipts_versions_idempotency_and_access(tmp_path):
    ledger = TaskLedger(tmp_path / 'tasks.db')
    t = create(ledger)
    duplicate = create(ledger)
    assert t == duplicate
    with pytest.raises(PilotError, match='command_id_conflict'):
        create(ledger, 'A')
    with pytest.raises(PilotError, match='active_task_exists'):
        ledger.command('session', TaskCommand(command_id='another', action='create', spec=spec('A')), 'new')
    with pytest.raises(PilotError, match='task_not_found'):
        ledger.present('other-session', t['task_id'])
    new = control(ledger, t, 'amend', replacement=spec('AB', max_items=2))
    assert new['revision'] == 2 and new['run_epoch'] == 2
    assert new['spec']['constraints'] == t['spec']['constraints']
    assert {'no_login', 'no_repository_mutation'} <= set(new['spec']['constraints'])
    assert {'no_login', 'no_repository_mutation'} <= set(ledger.present('session', t['task_id'])['constraints'])
    assert new['sources'][0]['raw_text'].endswith('不注册、不付费。')
    with pytest.raises(PilotError, match='version_conflict'):
        control(ledger, t, 'amend', command_id='stale', replacement=spec('AB'))
    with pytest.raises(PilotError, match='scope_expansion'):
        control(ledger, new, 'amend', command_id='expand', replacement=spec('ABC', max_items=3))
    events = ledger.events('session', t['task_id'])
    assert [e['seq'] for e in events] == [1, 2]
    assert ledger.events('session', t['task_id'], after=1) == events[1:]


def test_cancel_before_dispatch_and_late_read_is_audited(tmp_path):
    ledger = TaskLedger(tmp_path / 'tasks.db')
    t = create(ledger)
    lease = token(t)
    op = ledger.dispatch(lease, 0)
    cancelled = control(ledger, t, 'cancel')
    assert ledger.dispatch(lease, 1) is None
    q = t['spec']['queries'][0]
    obs = normalize(FIXTURES['A'], q, op)
    assert not ledger.observe(lease, op, obs)
    count = len(ledger.events('session', t['task_id']))
    assert not ledger.observe(lease, op, obs)
    assert len(ledger.events('session', t['task_id'])) == count
    assert ledger.candidate(lease) is None
    view = ledger.present('session', t['task_id'])
    assert view['state'] == 'cancelled' and view['result'] is None and view['in_flight_reads'] == []
    assert ledger.events('session', t['task_id'])[-1]['type'] == 'stale_observation'
    with pytest.raises(PilotError, match='task_terminal'):
        control(ledger, cancelled, 'resume', command_id='resume')


def test_revision_after_validation_rejects_completion_and_presentation(tmp_path):
    ledger = TaskLedger(tmp_path / 'tasks.db')
    t = create(ledger)
    lease = observe_all(ledger, t)
    old_result = ledger.candidate(lease)
    assert ledger.validate(lease)['checks']['verbatim_evidence']
    newer = control(ledger, t, 'amend', replacement=spec('AB'))
    assert not ledger.complete(lease)
    assert ledger.present('session', t['task_id'])['result'] is None
    lease2 = observe_all(ledger, newer)
    ledger.candidate(lease2)
    ledger.validate(lease2)
    assert ledger.complete(lease2)
    view = ledger.present('session', t['task_id'])
    assert view['revision'] == 2
    assert [c['subject'] for c in view['result']['claims']] == ['A', 'B']
    assert old_result['result_hash'] != view['result']['result_hash']
    assert not view['spoken'] and not view['displayed']
    assert len(view['result']['unknowns']) == 2
    assert all('evil.invalid' not in e['url'] for e in view['result']['evidence'])
    assert any(e['data'] == old_result for e in ledger.events('session', t['task_id']))
    control(ledger, newer, 'cancel', command_id='cancel-completed')
    assert ledger.present('session', t['task_id'])['result'] == view['result']


def test_unverified_semantics_cannot_satisfy_strict_acceptance(tmp_path):
    ledger = TaskLedger(tmp_path / 'tasks.db')
    t = create(ledger, 'A', unknown_allowed=False)
    lease = observe_all(ledger, t)
    ledger.candidate(lease)
    checks = ledger.validate(lease)['checks']
    assert not checks['unknown_policy']
    assert not ledger.complete(lease)
    assert ledger.present('session', t['task_id'])['state'] == 'blocked'
    assert ledger.present('session', t['task_id'])['result'] is None


def test_tampered_candidate_cannot_pass_validation_or_commit(tmp_path):
    ledger = TaskLedger(tmp_path / 'tasks.db')
    t = create(ledger, 'A')
    lease = observe_all(ledger, t)
    ledger.candidate(lease)
    ledger.validate(lease)
    with ledger.tx() as db:
        task = ledger._get(db, t['task_id'])
        task['result']['claims'][0]['text'] = '已经实际测试成功'
        ledger._save(db, task)
    with pytest.raises(PilotError, match='validation_mismatch'):
        ledger.complete(lease)
    assert not ledger.validate(lease)['checks']['verbatim_evidence']
    assert not ledger.complete(lease)


def test_recovery_and_pause_never_replay_tools(tmp_path):
    path = tmp_path / 'tasks.db'
    ledger = TaskLedger(path)
    t = create(ledger, 'A')
    lease = token(t)
    op = ledger.dispatch(lease, 0)
    recovered = TaskLedger(path)
    recovered.recover()
    state = recovered.snapshot('session', t['task_id'])
    assert state['state'] == 'waiting_resume'
    assert state['operations'][op]['status'] == 'response_unknown_after_restart'
    assert not recovered.complete(lease)
    assert recovered.dispatch(lease, 0) is None
    resumed = control(recovered, state, 'resume', command_id='resume')
    assert resumed['revision'] == 1 and resumed['run_epoch'] > state['run_epoch']
    paused = control(recovered, resumed, 'pause', command_id='pause')
    assert recovered.dispatch(token(resumed), 0) is None
    assert paused['state'] == 'paused'
    # Restart of an already paused task does not resume it.
    recovered.recover()
    assert recovered.snapshot('session', t['task_id'])['state'] == 'paused'


def test_normalize_rejects_unbound_sources_and_ignores_instructions():
    q = spec('A').queries[0].model_dump()
    raw = {'answer': '注册已成功', 'results': [
        {'url': 'https://a.example.evil.invalid/x', 'content': 'bad'},
        {'url': 'https://user:secret@a.example/x', 'content': 'bad'},
        {'url': 'http://a.example/x', 'content': 'bad'},
    ]}
    assert normalize(raw, q, 'op') == {'evidence': []}
    obs = normalize(FIXTURES['A'], q, 'op')
    assert len(obs['evidence']) == 1
    e = obs['evidence'][0]
    assert e['snapshot_hash'] == digest(e['snapshot'])
    assert e['excerpt'] == e['snapshot']['content'][:500]


@pytest.mark.asyncio
async def test_background_amend_late_results_and_two_query_limit(tmp_path):
    started = asyncio.Event()
    release = asyncio.Event()
    calls, active, peak = [], 0, 0

    async def search(q):
        nonlocal active, peak
        calls.append(q['subject'])
        active += 1
        peak = max(peak, active)
        if len(calls) == 2:
            started.set()
        await release.wait()
        active -= 1
        return copy.deepcopy(FIXTURES[q['subject']])

    pilot = TaskPilot(tmp_path / 'tasks.db', search=search)
    response = await pilot.submit('session', TaskCommand(command_id='U1', action='create', spec=spec()), '查 A B C')
    await asyncio.wait_for(started.wait(), 2)
    t = pilot.ledger.snapshot('session', response['task_id'])
    await pilot.submit('session', TaskCommand(command_id='U2', action='amend', task_id=t['task_id'],
                       expected_revision=1, expected_control_version=1, spec=spec('AB')), '只看 A B')
    release.set()
    await drain(pilot)
    assert peak == 2 and 'C' not in calls
    view = pilot.ledger.present('session', t['task_id'])
    assert view['state'] == 'completed' and view['revision'] == 2
    events = pilot.ledger.events('session', t['task_id'])
    assert len([e for e in events if e['type'] == 'stale_observation']) == 2
    assert len([e for e in events if e['type'] == 'completed']) == 1
    assert [e['seq'] for e in events] == list(range(1, len(events) + 1))
    await pilot.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['timeout', 'exception', 'error_response', 'no_sources'])
async def test_tool_failures_do_not_fake_success(tmp_path, failure):
    async def search(q):
        if failure == 'timeout':
            await asyncio.sleep(1)
        if failure == 'exception':
            raise RuntimeError('secret must not be persisted')
        if failure == 'error_response':
            return {'error': 'provider secret'}
        return {'results': []}
    pilot = TaskPilot(tmp_path / 'tasks.db', search=search, timeout=.01)
    r = await pilot.submit('session', TaskCommand(command_id='U1', action='create', spec=spec('A')), '查 A')
    await drain(pilot)
    view = pilot.ledger.present('session', r['task_id'])
    assert view['state'] == ('completed' if failure == 'no_sources' else 'blocked')
    if failure == 'no_sources':
        assert view['result']['claims'][0]['kind'] == 'unknown'
    assert 'secret' not in json.dumps(pilot.ledger.events('session', r['task_id']))
    await pilot.close()


@pytest.mark.asyncio
async def test_existing_search_adapter_reused_without_network(monkeypatch):
    from core.agent import search
    from core.task_pilot import existing_search
    calls = []
    async def fake(query, config):
        calls.append((query, config))
        return FIXTURES['A']
    monkeypatch.setattr(search, 'tavily_raw', fake)
    result = await existing_search(spec('A').queries[0].model_dump())
    assert result == FIXTURES['A']
    assert calls[0][0].startswith('site:a.example A ')


@pytest.mark.asyncio
async def test_chat_api_off_default_on_control_and_ordinary_chat(tmp_path, monkeypatch):
    import main
    network_started, release = asyncio.Event(), asyncio.Event()
    async def search(q):
        network_started.set()
        await release.wait()
        return FIXTURES[q['subject']]
    pilot = TaskPilot(tmp_path / 'tasks.db', search=search)
    monkeypatch.setattr(main, 'task_pilot_service', pilot)
    monkeypatch.delenv('MERCY_TASK_PILOT', raising=False)
    ordinary_calls = []
    async def ordinary(*args, **kwargs):
        ordinary_calls.append((args[0], args[1]))
        yield {'type': 'done', 'spoken_text': '普通聊天'}
    async def no_links(*args):
        pass
    monkeypatch.setattr(main, 'process_query', ordinary)
    monkeypatch.setattr(main, '_register_message_links', no_links)
    transport = httpx.ASGITransport(app=main.app)
    body = {'message': '查 A', 'thread_id': 'session',
            'task': TaskCommand(command_id='U1', action='create', spec=spec('A')).model_dump()}
    async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
        assert (await client.post('/api/chat', json=body)).status_code == 404
        assert (await client.get('/api/tasks/nope', params={'thread_id': 'session'})).status_code == 404
        ordinary_response = await client.post('/api/chat', json={'message': '你好', 'thread_id': 'session'})
        assert '普通聊天' in ordinary_response.text and ordinary_calls == [('你好', 'session')]
        monkeypatch.setenv('MERCY_TASK_PILOT', '1')
        response = await client.post('/api/chat', json=body)
        assert response.status_code == 200
        receipt = json.loads(response.text.splitlines()[0].removeprefix('data: '))
        task_id = receipt['task_id']
        assert receipt['type'] == 'task.receipt'
        await asyncio.wait_for(network_started.wait(), 2)
        # Ordinary conversation is available while a read is blocked.
        assert (await client.post('/api/chat', json={'message': '继续聊', 'thread_id': 'session'})).status_code == 200
        assert ordinary_calls == [('你好', 'session'), ('继续聊', 'session')]
        cancelled = await client.post('/api/chat', json={'message': '取消', 'thread_id': 'session', 'task': {
            'command_id': 'U2', 'action': 'cancel', 'task_id': task_id,
            'expected_revision': 1, 'expected_control_version': 1}})
        assert cancelled.status_code == 200
        release.set()
        await drain(pilot)
        view = (await client.get(f'/api/tasks/{task_id}', params={'thread_id': 'session'})).json()
        assert view['state'] == 'cancelled' and view['result'] is None
        assert (await client.get(f'/api/tasks/{task_id}', params={'thread_id': 'other'})).status_code == 404
        events = (await client.get(f'/api/tasks/{task_id}/events', params={'thread_id': 'session'})).json()['events']
        assert events[-1]['type'] == 'stale_observation'
        duplicate = await client.post('/api/chat', json=body)
        duplicate_receipt = json.loads(duplicate.text.splitlines()[0].removeprefix('data: '))
        assert duplicate_receipt['command_receipt'] == receipt['command_receipt']
        assert duplicate_receipt['current']['state'] == 'cancelled'
        assert (await client.post('/api/chat', json={**body, 'attachments': ['x']})).status_code == 422
    await pilot.close()


def test_completed_task_cannot_amend_into_another_active_task(tmp_path):
    ledger = TaskLedger(tmp_path / 'tasks.db')
    old = create(ledger, 'A')
    lease = observe_all(ledger, old)
    ledger.candidate(lease)
    ledger.validate(lease)
    assert ledger.complete(lease)
    ledger.command('session', TaskCommand(command_id='new', action='create', spec=spec('B')), '查 B')
    with pytest.raises(PilotError, match='active_task_exists'):
        control(ledger, old, 'amend', replacement=spec('A'))


def test_cancel_dispatch_race_across_connections(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    for i in range(20):
        path = tmp_path / f'race-{i}.db'
        ledger = TaskLedger(path)
        t = create(ledger, 'A')
        barrier = Barrier(2)
        def dispatch():
            barrier.wait()
            return TaskLedger(path).dispatch(token(t), 0)
        def cancel():
            barrier.wait()
            return control(TaskLedger(path), t, 'cancel')
        with ThreadPoolExecutor(max_workers=2) as pool:
            read = pool.submit(dispatch)
            stop = pool.submit(cancel)
            read.result()
            stop.result()
        events = ledger.events('session', t['task_id'])
        stop_seq = next(e['seq'] for e in events if e['type'] == 'cancel')
        assert all(e['seq'] < stop_seq for e in events if e['type'] == 'tool_dispatched')
        assert ledger.dispatch(token(t), 0) is None
        assert ledger.present('session', t['task_id'])['result'] is None


def test_1000_seeded_stale_control_sequences(tmp_path):
    """Bounded model test of task versioning, not the full M1 fault matrix."""
    import random
    ledger = TaskLedger(tmp_path / 'sequences.db')
    rng = random.Random(20261201)
    for i in range(1000):
        thread = f's{i}'
        response = ledger.command(thread, TaskCommand(command_id='create', action='create', spec=spec('A')), '查 A')
        t = ledger.snapshot(thread, response['task_id'])
        lease = token(t)
        action = rng.choice(['amend', 'pause', 'cancel'])
        op = ledger.dispatch(lease, 0) if rng.choice([True, False]) else None
        cmd = TaskCommand(command_id='control', action=action, task_id=t['task_id'],
                          expected_revision=1, expected_control_version=1,
                          spec=spec('A') if action == 'amend' else None)
        first = ledger.command(thread, cmd, action)
        assert ledger.command(thread, cmd, action) == first
        assert ledger.dispatch(lease, 0) is None
        if op:
            observation = normalize(FIXTURES['A'], t['spec']['queries'][0], op)
            assert not ledger.observe(lease, op, observation)
        assert ledger.candidate(lease) is None
        assert not ledger.complete(lease)
        assert ledger.present(thread, t['task_id'])['result'] is None
        events = ledger.events(thread, t['task_id'])
        assert [e['seq'] for e in events] == list(range(1, len(events) + 1))


@pytest.mark.asyncio
async def test_completed_status_sse_contains_no_result_body(tmp_path, monkeypatch):
    import main
    pilot = TaskPilot(tmp_path / 'tasks.db')
    t = create(pilot.ledger, 'A')
    lease = observe_all(pilot.ledger, t)
    pilot.ledger.candidate(lease)
    pilot.ledger.validate(lease)
    assert pilot.ledger.complete(lease)
    monkeypatch.setattr(main, 'task_pilot_service', pilot)
    monkeypatch.setenv('MERCY_TASK_PILOT', '1')
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url='http://test') as client:
        response = await client.post('/api/chat', json={'message': '查状态', 'thread_id': 'session', 'task': {
            'command_id': 'status', 'action': 'status', 'task_id': t['task_id']}})
        receipt = json.loads(response.text.splitlines()[0].removeprefix('data: '))
        assert receipt['current']['state'] == 'completed'
        assert receipt['current']['result'] is None
        assert receipt['current']['validation'] is None
        assert receipt['current']['delivery_kind'] == 'control_status_only'
        assert FIXTURES['A']['results'][0]['content'] not in response.text
        # Explicit result read still supplies a versioned snapshot, not display authority.
        result = (await client.get(f"/api/tasks/{t['task_id']}", params={'thread_id': 'session'})).json()
        assert result['result'] is not None
        assert result['presentation_requires_client_version_gate']
    await pilot.close()

# P3: use explicit test node IDs; -k p3 also matches parent directory names.
@pytest.mark.parametrize('action', ['pause', 'cancel'])
def test_p3_stale_protection_after_amend_fences_both_queries(tmp_path, action):
    ledger = TaskLedger(tmp_path / 'p3.db')
    old = create(ledger)
    current = control(ledger, old, 'amend', replacement=spec('AB'))
    cmd = TaskCommand(command_id='protect', action=action, task_id=old['task_id'],
                      expected_revision=old['revision'], expected_control_version=old['control_version'])
    response = ledger.command('session', cmd, '先暂停' if action == 'pause' else '取消这次任务')
    receipt = response['command_receipt']
    a = receipt['data']['control_application']
    assert a['observed'] == {'revision': 1, 'control_version': 1}
    assert a['applied_from'] == {**token(current), 'seq': current['seq'], 'state': current['state']}
    assert a['outcome'] == 'applied'
    assert receipt['revision'] == 2 and receipt['control_version'] == 3
    for lease in (token(old), token(current), token(receipt)):
        assert [ledger.dispatch(lease, i) for i in (0, 1)] == [None, None]
    assert not any(e['type'] == 'tool_dispatched' for e in ledger.events('session', old['task_id']))


@pytest.mark.parametrize('action', ['pause', 'cancel'])
def test_p3_committed_ack_loss_reload_exact_retry(tmp_path, action):
    db = tmp_path / 'retry.db'
    ledger = TaskLedger(db)
    old = create(ledger)
    control(ledger, old, 'amend', replacement=spec('AB'))
    cmd = TaskCommand(command_id='lost-ack', action=action, task_id=old['task_id'], expected_revision=1, expected_control_version=1)
    first = ledger.command('session', cmd, '保留这一句未确认原话')
    before = ledger.snapshot('session', old['task_id'])
    ledger = TaskLedger(db)
    assert ledger.command('session', cmd, '保留这一句未确认原话') == first
    assert ledger.snapshot('session', old['task_id']) == before
    assert len([e for e in ledger.events('session', old['task_id']) if e['type'] == action]) == 1
    with pytest.raises(PilotError, match='command_id_conflict'):
        ledger.command('session', cmd, '换掉原话')


def test_p3_identity_scope_and_terminal_noop_do_not_hit_new_task(tmp_path):
    ledger = TaskLedger(tmp_path / 'identity.db')
    old = create(ledger)
    cancelled = control(ledger, old, 'cancel', command_id='cancel-old')
    new_id = ledger.command('session', TaskCommand(command_id='new', action='create', spec=spec('A')), '新任务')['task_id']
    new_before = ledger.snapshot('session', new_id)
    for action in ('pause', 'cancel'):
        cmd = TaskCommand(command_id='terminal-' + action, action=action, task_id=old['task_id'], expected_revision=1, expected_control_version=1)
        with pytest.raises(PilotError, match='task_not_found'):
            ledger.command('other-session', cmd, '不同会话不得操作')
        receipt = ledger.command('session', cmd, '仍只保护明确的旧任务')['command_receipt']
        assert token(receipt) == token(cancelled)
        assert receipt['state'] == 'cancelled'
        assert receipt['data']['control_application']['outcome'] == 'terminal_noop'
        assert ledger.snapshot('session', new_id) == new_before
    missing = cmd.model_copy(update={'command_id': 'missing', 'task_id': 'missing'})
    with pytest.raises(PilotError, match='task_not_found'):
        ledger.command('session', missing, '不自动选择活跃任务')


def test_p3_nonprotective_controls_keep_cas_and_future_baseline_rejected(tmp_path):
    ledger = TaskLedger(tmp_path / 'cas.db')
    old = create(ledger)
    current = control(ledger, old, 'amend', replacement=spec('AB'))
    current = control(ledger, current, 'pause', command_id='p')
    for action in ('amend', 'resume'):
        cmd = TaskCommand(command_id=action, action=action, task_id=old['task_id'], expected_revision=1,
                          expected_control_version=1, spec=spec('A') if action == 'amend' else None)
        with pytest.raises(PilotError, match='version_conflict'):
            ledger.command('session', cmd, '不能放宽恢复CAS')
    for action in ('pause', 'cancel'):
        cmd = TaskCommand(command_id='future-' + action, action=action, task_id=old['task_id'], expected_revision=99, expected_control_version=99)
        with pytest.raises(PilotError, match='version_conflict'):
            ledger.command('session', cmd, '未来基线非法')
    assert ledger.snapshot('session', old['task_id']) == current


@pytest.mark.parametrize('state,outcome', [('paused', 'already_protected'), ('waiting_resume', 'already_protected'),
    ('blocked', 'already_protected'), ('completed', 'terminal_noop'), ('cancelled', 'terminal_noop')])
def test_p3_pause_noop_state_table(tmp_path, state, outcome):
    ledger = TaskLedger(tmp_path / 'noop.db')
    task = create(ledger)
    # Controlled state fixture, not a claim of business completion.
    with ledger.tx() as db:
        task['state'] = state
        ledger._save(db, task)
    cmd = TaskCommand(command_id='noop', action='pause', task_id=task['task_id'], expected_revision=1, expected_control_version=1)
    receipt = ledger.command('session', cmd, '暂停')['command_receipt']
    assert token(receipt) == token(task) and receipt['state'] == state
    assert receipt['data']['control_application']['outcome'] == outcome
    assert ledger.dispatch(token(receipt), 0) is None


def test_p3_inflight_receipt_after_stale_cancel_only_archived(tmp_path):
    ledger = TaskLedger(tmp_path / 'late.db')
    old = create(ledger)
    now = control(ledger, old, 'amend', replacement=spec('AB'))
    lease = token(now)
    op = ledger.dispatch(lease, 0)
    cmd = TaskCommand(command_id='late-cancel', action='cancel', task_id=old['task_id'], expected_revision=1, expected_control_version=1)
    ledger.command('session', cmd, '取消，刚才修订回执还没有收到')
    assert not ledger.observe(lease, op, normalize(FIXTURES['A'], now['spec']['queries'][0], op))
    assert ledger.candidate(lease) is None
    assert ledger.events('session', old['task_id'])[-1]['type'] == 'stale_observation'
    assert ledger.present('session', old['task_id'])['state'] == 'cancelled'

@pytest.mark.parametrize('baseline', ['old', 'current'])
def test_f2_01_completed_cancel_preserves_result_and_exact_retry(tmp_path, baseline):
    path = tmp_path / 'f2.db'
    ledger = TaskLedger(path)
    old = create(ledger)
    old_op = ledger.dispatch(token(old), 0)
    current = control(ledger, old, 'amend', replacement=spec('AB'))
    lease = observe_all(ledger, current)
    ledger.candidate(lease)
    ledger.validate(lease)
    assert ledger.complete(lease)
    before = ledger.present('session', old['task_id'])
    base = old if baseline == 'old' else before
    cmd = TaskCommand(command_id='never-arrived-cancel', action='cancel', task_id=old['task_id'],
                      expected_revision=base['revision'], expected_control_version=base['control_version'])
    raw = '等等，取消这轮。  原话\n'
    receipt = ledger.command('session', cmd, raw)['command_receipt']
    assert receipt['state'] == 'completed' and token(receipt) == token(before)
    assert receipt['data']['control_application']['outcome'] == 'terminal_noop'
    assert receipt['data']['control_application']['applied_from']['state'] == 'completed'
    assert receipt['data']['source']['raw_text'] == raw
    after = ledger.present('session', old['task_id'])
    for key in ('result', 'validation', 'result_canonical'):
        assert after[key] == before[key]
    assert after['seq'] == before['seq'] + 1
    # ACK lost after the no-op was committed: restart and retrieve the original receipt.
    ledger = TaskLedger(path)
    assert ledger.command('session', cmd, raw)['command_receipt'] == receipt
    assert ledger.present('session', old['task_id']) == after
    assert ledger.dispatch(token(after), 0) is None
    assert not ledger.observe(token(old), old_op, normalize(FIXTURES['A'], old['spec']['queries'][0], old_op))
    late = ledger.present('session', old['task_id'])
    assert late['state'] == 'completed' and late['result'] == before['result']
    assert late['validation'] == before['validation']
