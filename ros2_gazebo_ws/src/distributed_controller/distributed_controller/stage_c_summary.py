"""Stage C results through the first physical fault, including its simulation epoch."""
from collections import Counter
import csv
import gzip
import hashlib
import json
import numpy as np
from pathlib import Path
from distributed_controller.physical_audit import audit_traces, load_physics
ROOT = Path(__file__).resolve().parents[4]

OUTCOME_FIELDS = ('arrived', 'time_s', 'min_clearance_mm', 'tier1_rejections', 'tier2_cycles',
    'bad_motion', 'motion_after_first_rejection', 'rejected_certificate_fleet_cycles',
    'slack_fleet_cycles', 'contact', 'startup', 'certified_complete', 'passed', 'termination',
    'failed_gates', 'branch_counts', 'task_cutoff_source_epoch_ns', 'control_cycles', 'raw_saturation_rows')
COMMAND_FIELDS = ('source_epoch_ns', 'sequence', 'raw', 'net', 'command_brake', 'motion_published',
    'brake_published', 'original_candidate_qualified', 'original_qualification_reason', 'source_states', 'mode')
PHYSICAL_FIELDS = ('stamp_ns', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'v', 'omega', 'vx', 'vy', 'vz',
    'wx', 'wy', 'wz', 'raw_v', 'raw_w', 'ref_v', 'ref_w', 'torque_l', 'torque_r',
    'controller_raw_v', 'controller_raw_w', 'requested_net_a', 'requested_net_alpha',
    'motor_memory_pre_l', 'motor_memory_pre_r', 'wheel_velocity_l', 'wheel_velocity_r',
    'ground_contacts', 'body_contacts', 'peer_contacts', 'wall_contacts', 'fault_code')
FAULT_PHYSICAL_FIELDS = ('stamp_ns', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'v', 'omega',
    'vx', 'vy', 'vz', 'wx', 'wy', 'wz', 'torque_l', 'torque_r',
    'motor_memory_pre_l', 'motor_memory_pre_r', 'wheel_velocity_l', 'wheel_velocity_r',
    'ground_contacts', 'body_contacts', 'peer_contacts', 'wall_contacts')


def open_log(path):
    path = Path(path)
    if not path.exists():
        path = path.with_name(path.name + '.gz')
    return gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()


def rows(path, end_epoch_ns=None, epoch_field='source_epoch_ns'):
    with open_log(path) as stream:
        for line in stream:
            row = json.loads(line)
            if end_epoch_ns is None or row[epoch_field] <= end_epoch_ns:
                yield row


def task_bounds(path, result=None):
    result = json.loads((path / 'diagnostic_result.json').read_text()) if result is None else result
    live_path = path / 'live_stop_violation.json'
    live = json.loads(live_path.read_text()) if live_path.exists() else None
    fault = result['physical_task_raw_including_shutdown_tail']['physical_fault']
    epochs = [record['epoch_ns'] for record in (live, fault) if record is not None]
    first_fault = min(epochs) if epochs else None
    if first_fault is not None:
        control_end, physical_end = first_fault - 1, first_fault
    else:
        decision = result['task_decision_before_tail']
        control_end = result['native_task_completion_source_epoch_ns']
        if control_end is None:
            control_end = decision['last_common_physics_epoch_ns']
        physical_end = decision['actual_completion_epoch_ns']
        if physical_end is None:
            physical_end = decision['last_common_physics_epoch_ns']
    return {'fault_epoch_ns': first_fault, 'control_end_epoch_ns': control_end,
            'physical_end_epoch_ns': physical_end}


def deadline_statistics(path, bounds, result=None):
    """Count task deadlines and the unreleased gate that halted an incomplete task."""
    cutoff = bounds['physical_end_epoch_ns']
    total = samples = positive = previous = increments = 0
    first = None
    with open_log(path / 'amr_0_physics.csv') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        stamp, counter = header.index('stamp_ns'), header.index('barrier_deadlines')
        for row in reader:
            epoch, value = int(row[stamp]), int(row[counter])
            if epoch >= cutoff:
                break
            samples += 1
            total += value
            increments += value - previous
            previous = value
            positive += value > 0
            if value and first is None:
                first = epoch
    include_terminal = result is not None and bounds['fault_epoch_ns'] is None and not result['normal_task_complete']
    timeout_epochs = [row['source_epoch_ns'] for row in rows(path / 'lockstep.jsonl')
        if (row['source_epoch_ns'] < cutoff or include_terminal) and not row['released']
        and (row.get('reason') == 'controller_wall_timeout' or row.get('wait_s', 0.) >= 30.)]
    timeouts = len(timeout_epochs)
    scope = 'stamp_ns < physical_end_epoch_ns; shared fleet gate from robot 0 only'
    if any(epoch >= cutoff for epoch in timeout_epochs):
        scope += '; terminal unreleased wall timeout included beyond live-reader endpoint'
    return {'scope': scope,
        'cutoff_epoch_ns': cutoff, 'physics_rows': samples, 'barrier_deadlines_sum': total,
        'positive_counter_rows': positive,
        'deadline_counter_increments': increments, 'deadline_counter_last': previous,
        'first_nonzero_epoch_ns': first, 'actual_lockstep_wall_timeouts': timeouts,
        'execution_valid': timeouts == 0}


def distribution(values, budget):
    count = len(values)
    over = sum(value > budget for value in values)
    return {'samples': count, **dict(zip(('p50_ms', 'p99_ms', 'max_ms'),
        np.percentile(values, [50, 99, 100]).tolist() if count else [None]*3)),
        'budget_ms': budget, 'overrun_count': over, 'overrun_rate': over/count if count else None}


def control_statistics(path, method, config, cutoff):
    timing = {key: [] for key in ('chain', 'qp', 'ocp', 'replan', 'hold', 'cold', 'warm')}
    tier1 = tier2 = rejected = slack = cycles = 0
    branches, errors, slacks, domains, publication = Counter(), [], [], [], []
    tolerance = config['common'].get('qp', {}).get('feasibility_tolerance', 1e-9)
    for robot_id in (0, 1):
        counts = dict(control_frames=0, motion_publications=0, rejected_certificate_frames=0,
            unqualified_motion_publications=0, motion_after_first_rejection=0, tier2_frames=0,
            soft_motion_publications=0)
        first = None
        for row in rows(path / f'amr_{robot_id}_native_control.jsonl', cutoff):
            robots = row.get('robots', [])
            reject = bool(robots) and row.get('original_candidate_qualified') is not True
            if reject and first is None:
                first = row['source_epoch_ns']
            own = robots[robot_id] if robots else {}
            counts['control_frames'] += 1
            counts['rejected_certificate_frames'] += reject
            counts['tier2_frames'] += own.get('tier') == 2
            if row.get('motion_published'):
                counts['motion_publications'] += 1
                counts['unqualified_motion_publications'] += reject
                counts['motion_after_first_rejection'] += first is not None
                counts['soft_motion_publications'] += own.get('tier') == 2 or own.get('maximum_slack', 0.) > 0
            if robot_id:
                continue
            cycles += 1
            soft = sum(robot.get('tier') == 2 for robot in robots)
            tier2 += soft > 0
            if method != 'dmpc' or row.get('timing', {}).get('replanned'):
                tier1 += soft
            rejected += reject
            slack += any(robot.get('maximum_slack', 0.) > 0 for robot in robots)
            branches.update(pair['selected_branch'] for pair in row.get('pairs', []))
            if row.get('error'):
                errors.append({'source_epoch_ns': row['source_epoch_ns'], 'error': row['error']})
            for robot in robots:
                slacks.append(robot.get('maximum_slack', 0.))
                u = np.asarray(robot['raw_control'])
                domains.append(bool(np.all(u >= np.asarray(robot['input_box_lower']) - tolerance)
                    and np.all(u <= np.asarray(robot['input_box_upper']) + tolerance)))
            chain = row.get('full_online_chain_s')
            if chain is not None:
                timing['chain'].append(chain * 1000)
                timing['cold' if row['cold_start'] else 'warm'].append(chain * 1000)
            if method != 'dmpc' and row.get('qp_s') is not None:
                timing['qp'].append(row['qp_s'] * 1000)
            if method == 'dmpc' and row.get('timing', {}).get('replanned'):
                timing['replan'].append(row['timing']['replan_round_s'] * 1000)
                timing['ocp'].extend(robot['planner']['ocp_seconds'] * 1000 for robot in robots
                    if robot['planner']['ocp_seconds'] is not None)
            elif method == 'dmpc' and chain is not None:
                timing['hold'].append(chain * 1000)
        publication.append({'robot_id': robot_id, 'first_rejected_epoch_ns': first, **counts})
    return {'control_cycles': cycles, 'tier1_rejections': tier1, 'tier2_fleet_cycles': tier2,
        'rejected_certificate_fleet_cycles': rejected, 'slack_fleet_cycles': slack,
        'branch_counts': dict(branches), 'publication': publication, 'controller_errors': errors,
        'maximum_safety_slack': max(slacks, default=0), 'input_box_passed': all(domains),
        'native_timing': {key: distribution(values, 100 if key in ('ocp', 'replan') else 20)
                          for key, values in timing.items()}}


def lockstep_statistics(path, bounds, result):
    publication_done, replanned = {}, set()
    for row in rows(path / 'amr_0_native_control.jsonl', bounds['control_end_epoch_ns']):
        publication_done[row['source_epoch_ns']] = row['all_publish_done_steady_ns']
        if row.get('timing', {}).get('replanned'):
            replanned.add(row['source_epoch_ns'])
    all_gates = list(rows(path / 'lockstep.jsonl'))
    decision = result['task_decision_steady_ns']
    gate_end = bounds['control_end_epoch_ns'] if bounds['fault_epoch_ns'] is not None else bounds['physical_end_epoch_ns']
    gates = [row for row in all_gates if row['source_epoch_ns'] <= gate_end
             and (bounds['fault_epoch_ns'] is not None or row['event_steady_ns'] <= decision)]
    released = [row for row in gates if row['released']]
    violations = sum(any((not command['brake'] and command['source_epoch_ns'] != row['source_epoch_ns'])
        or command['publish_steady_ns'] > command['apply_steady_ns'] for command in row['commands']) for row in released)
    publication_violations = sum(any(command['apply_steady_ns'] < publication_done[row['source_epoch_ns']]
        for command in row['commands']) for row in released if row['source_epoch_ns'] in publication_done)
    release_epochs = {row['source_epoch_ns']: row for row in released}
    steps = {epoch: 0 for epoch in release_epochs}
    physics_before_output = unreleased_advances = 0
    failed_epoch = min((row['source_epoch_ns'] for row in gates if not row['released']), default=None)
    with open_log(path / 'amr_0_physics.csv') as stream:
        for row in csv.DictReader(stream):
            epoch, sampled = int(row['stamp_ns']), int(row['physics_steady_ns'])
            if epoch > bounds['physical_end_epoch_ns']:
                break
            if epoch == bounds['fault_epoch_ns']:
                continue
            if bounds['fault_epoch_ns'] is None and sampled > decision:
                continue
            source = (epoch - 1) // 20_000_000 * 20_000_000
            if source in release_epochs:
                steps[source] += 1
                physics_before_output += sampled < release_epochs[source]['event_steady_ns']
            if failed_epoch is not None and epoch > failed_epoch:
                unreleased_advances += 1
    return {'clock_mode': 'lockstep', 'cycles': len(gates), 'released_cycles': len(released),
        'scope': 'simulation epochs through task endpoint inclusive; raw tail retained',
        'waited_cycles': sum(row['waited'] for row in gates), 'max_wait_s': max((row['wait_s'] for row in gates), default=0),
        'total_wait_s': sum(row['wait_s'] for row in gates), 'failed_cycles': len(gates) - len(released),
        'command_epoch_or_publication_violations': violations, 'publication_completion_violations': publication_violations,
        'physics_steps_checked': sum(steps.values()), 'complete20ms_periods': sum(count == 20 for count in steps.values()),
        'physics_advance_before_output_count': physics_before_output, 'unreleased_physics_advances': unreleased_advances,
        'period_step_limit_violations': sum(count > 20 for count in steps.values()),
        'dmpc_replanning_unfinished_advances': sum(any(command['apply_steady_ns'] < publication_done[row['source_epoch_ns']]
            for command in row['commands']) for row in released if row['source_epoch_ns'] in replanned),
        'source_epoch_step_violations': sum(b['source_epoch_ns'] - a['source_epoch_ns'] != 20_000_000
                                          for a, b in zip(released, released[1:])),
        'source': str((path / 'lockstep.jsonl').relative_to(ROOT))}


def pilot_metrics(path, method):
    config = json.loads((path / 'native_task_config.json').read_text())
    result = json.loads((path / 'diagnostic_result.json').read_text())
    bounds = task_bounds(path, result)
    controls = control_statistics(path, method, config, bounds['control_end_epoch_ns'])
    timing = controls['native_timing']
    names = {'full20ms_chain': 'chain', 'dmpc_single_car_ocp': 'ocp', 'dmpc100ms_replan': 'replan',
             'dmpc20ms_hold': 'hold', 'cold_full20ms_chain': 'cold', 'warm_full20ms_chain': 'warm'}
    native = {name: {'samples': timing[key]['samples'], 'p50_ms': timing[key]['p50_ms'],
        'p99_ms': timing[key]['p99_ms'], 'max_ms': timing[key]['max_ms'], 'budget_ms': timing[key]['budget_ms'],
        'over_budget_count': timing[key]['overrun_count'], 'over_budget_fraction': timing[key]['overrun_rate']}
        for name, key in names.items()}
    return {'publication': controls['publication'], 'native_timing': native,
            'lockstep': lockstep_statistics(path, bounds, result),
            'execution_validity': deadline_statistics(path, bounds, result)}


def summary(path, method, config, run_rc):
    result = json.loads((path / 'diagnostic_result.json').read_text())
    bounds = task_bounds(path, result)
    physical = result['physical_task_raw_including_shutdown_tail']
    tolerance = config['common'].get('qp', {}).get('feasibility_tolerance', 1e-9)
    controls = control_statistics(path, method, config, bounds['control_end_epoch_ns'])
    if bounds['fault_epoch_ns'] is None:
        geo = json.loads((path / 'swept_audit.json').read_text())
        raw_saturations = physical['raw_saturated1ms_rows']
        wheel_saturations = physical['wheel_saturated1ms_rows']
        contact = False
    else:
        traces = [load_physics(path / f'amr_{robot}_physics.csv', bounds['fault_epoch_ns']) for robot in (0, 1)]
        geo = audit_traces(config, traces)
        raw_saturations = sum(int(np.count_nonzero(np.any(
            np.column_stack([trace['raw_saturated_v'], trace['raw_saturated_w']]) != 0, axis=1)
            & (trace['stamp_ns'] < bounds['fault_epoch_ns']))) for trace in traces)
        wheel_saturations = sum(int(np.count_nonzero(np.any(
            np.column_stack([trace['wheel_saturated_l'], trace['wheel_saturated_r']]) != 0, axis=1)
            & (trace['stamp_ns'] < bounds['fault_epoch_ns']))) for trace in traces)
        contact = any(np.any(trace[key] != 0) for trace in traces for key in ('body_contacts', 'peer_contacts', 'wall_contacts'))
    transport = {}
    residual = np.zeros(2)
    raw_ok = slew_ok = True
    limits = config['runtime']['robust_control']
    delta = np.array([limits['linear_slew_limit_mps2'], limits['angular_slew_limit_radps2']])
    metadata_end = bounds['control_end_epoch_ns'] if bounds['fault_epoch_ns'] is not None else bounds['physical_end_epoch_ns']
    for robot in range(2):
        spans, previous = [], None
        original_failed = False
        phases = {}
        for report in rows(path / f'amr_{robot}_execution.jsonl', metadata_end, 'stamp_ns'):
            phases[report['phase']] = phases.get(report['phase'], 0) + 1
            if report['phase'] == 1:
                spans.append((report['apply_steady_ns'] - report['source_steady_ns']) / 1e6)
                u = np.asarray(report['raw_control'])
                raw_ok &= bool(np.all(np.abs(u) <= np.array([1.8, 1.3]) + 2e-10))
                current = np.asarray(report['requested_net'])
                slew_ok &= bool(np.all(np.abs(current - (np.zeros(2) if previous is None else previous)) <= delta + tolerance))
                previous = current
                original_failed |= not report.get('valid', False)
            if report['phase'] == 2:
                residual = np.maximum(residual, report['maximum_net_error'])
                original_failed |= not report.get('valid', False) or not report.get('diagnostic_original20ms_gate_passed', False)
        event_counts, diagnostic, retirements = {}, 0, 0
        for event in rows(path / f'amr_{robot}_native_execution.jsonl', metadata_end, 'stamp_ns'):
            kind = event.get('history_event', '')
            event_counts[kind] = event_counts.get(kind, 0) + 1
            diagnostic += kind == 'diagnostic_model_assumed_continuation'
            retirements += kind == 'diagnostic_candidate_retired_without_execution_grant'
            if kind == 'actual_complete_fleet_hold':
                original_failed |= not event.get('history_committed', False)
                if method == 'full':
                    original_failed |= not event.get('pair_history_committed', False)
        status = json.loads((path / f'amr_{robot}_controller_status.json').read_text())
        lost = {key: status.get(key, 0) for key in ('unpublished_metrics', 'missing_control_frames',
                'missing_execution_events', 'unpublished_execution_events')}
        transport[str(robot)] = {
            'actual_applies': len(spans), 'source_to_apply_ms': dict(zip(('p50', 'p99', 'max'),
                (np.percentile(spans, (50, 99, 100)).tolist() if spans else [None, None, None]))),
            'over20ms_count': sum(value > 20 for value in spans),
            'over20ms_fraction': (sum(value > 20 for value in spans) / len(spans) if spans else None),
            'original_execution_certification': not original_failed if spans else None,
            'diagnostic_continuation_count': diagnostic, 'diagnostic_retirement_count': retirements,
            'event_counts': event_counts, 'report_phase_counts': phases, 'lost_records': lost}
    gates = {
        'normal_task_complete': result['normal_task_complete'] and run_rc == 0,
        'original90s_horizon': result['task_completion_time_s'] is not None and result['task_completion_time_s'] <= 90,
        'true20mm_swept_clearance': geo['required_clearance_passed'],
        'complete_physics_epochs': geo['missing_epochs'] == 0,
        'no_controller_errors': not controls['controller_errors'],
        'full_zero_tier2_and_slack': method != 'full' or controls['tier2_fleet_cycles'] == 0 and controls['maximum_safety_slack'] == 0,
        'full_input_box': method != 'full' or controls['input_box_passed'],
        'physical_raw_input_limits': raw_ok and raw_saturations == 0,
        'actual_net_slew_limits': slew_ok,
        'actual_net_residual_covered': bool(np.all(residual <= np.asarray(config['experiment']['disturbance_bounds']) + 2e-10)),
        'no_physical_fault_or_wheel_saturation': physical['physical_fault'] is None and wheel_saturations == 0,
        'complete_raw_records': not result['missing_direct_record_files'] and not result['trailing_incomplete_record_files']
            and all(not any(robot['lost_records'].values()) for robot in transport.values()),
        'inactive_and_children_closed': result['shutdown']['inactive_confirmed'] and result['shutdown']['cleanup']['complete']}
    bad = any(row['unqualified_motion_publications'] or row['motion_after_first_rejection'] for row in controls['publication'])
    gates['full_no_motion_after_unqualified_certificate'] = method != 'full' or not bad
    lockstep = lockstep_statistics(path, bounds, result)
    gates['lockstep_complete_commands'] = (lockstep['command_epoch_or_publication_violations'] == 0
        and lockstep['publication_completion_violations'] == 0 and lockstep['failed_cycles'] == 0
        and lockstep['physics_advance_before_output_count'] == 0 and lockstep['unreleased_physics_advances'] == 0)
    validity = deadline_statistics(path, bounds, result)
    result_passed = all(gates.values())
    gates['zero_lockstep_wall_timeouts'] = validity['execution_valid']
    return {**controls, 'method': method, 'normal_task_complete': result['normal_task_complete'],
            'task_completion_time_s': result['task_completion_time_s'],
            'minimum_true_swept_clearance_m': geo['minimum_swept_clearance_lower_bound_m'],
            'maximum_measured_net_error': residual.tolist(), 'raw_saturation_rows': raw_saturations,
            'physical_contact': bool(contact),
            'task_bounds': bounds, 'task_cutoff_source_epoch_ns': bounds['control_end_epoch_ns'],
            'termination': 'actual_physical_fault' if bounds['fault_epoch_ns'] is not None else result['termination'],
            'execution_valid': validity['execution_valid'], 'execution_validity': validity,
            'result_passed': result_passed,
            'gates': gates, 'passed': all(gates.values()), 'transport_metrics': transport, 'lockstep': lockstep,
            'directory': str(path.relative_to(ROOT))}


def task_statistics(folder, name):
    config = json.loads((folder / f'{name}.json').read_text())
    run = folder / 'runs' / name
    rc = json.loads((folder / f'{name}_returncode.json').read_text())['run_rc']
    result = summary(run, config['diagnostic']['method_alias'], config, rc)
    raw = json.loads((run / 'diagnostic_result.json').read_text())
    start = next((row['stage_c_start_contract'] for row in rows(run / 'telemetry.jsonl')
                  if 'stage_c_start_contract' in row), None)
    bad = sum(row['unqualified_motion_publications'] for row in result['publication'])
    certified = result['passed'] and result['tier2_fleet_cycles'] == 0 and result['maximum_safety_slack'] == 0 and bad == 0
    chain = result['native_timing']['chain']
    record = {'task': name, 'profile': config['stage_c']['family'], 'method': result['method'],
        'seed': config['experiment']['seed'], 'arrived': result['normal_task_complete'],
        'time_s': result['task_completion_time_s'], 'min_clearance_mm': result['minimum_true_swept_clearance_m'] * 1000,
        'tier1_rejections': result['tier1_rejections'], 'tier2_cycles': result['tier2_fleet_cycles'],
        'bad_motion': bad, 'motion_after_first_rejection': sum(row['motion_after_first_rejection'] for row in result['publication']),
        'p50_ms': chain['p50_ms'], 'p99_ms': chain['p99_ms'], 'overrun_rate': chain['overrun_rate'],
        'native_timing': result['native_timing'], 'contact': result['physical_contact'], 'certified_complete': certified,
        'execution_valid': result['execution_valid'], 'execution_validity': result['execution_validity'],
        'execution_status': 'valid' if result['execution_valid'] else 'execution_invalid',
        'passed': result['passed'], 'termination': result['termination'], 'failed_gates': [key for key, value in result['gates'].items() if not value],
        'startup': 'accepted' if start and all(row['accepted'] for row in start) else 'rejected',
        'wall_s': raw['wall_time_s'], 'source_summary': str((folder / f'{name}_summary.json').relative_to(ROOT))}
    record.update({key: result[key] for key in ('control_cycles', 'rejected_certificate_fleet_cycles',
        'slack_fleet_cycles', 'branch_counts', 'task_cutoff_source_epoch_ns', 'raw_saturation_rows')})
    record['result_metrics'] = {key: record[key] for key in OUTCOME_FIELDS}
    record['result_metrics'].update(passed=result['result_passed'],
        certified_complete=result['result_passed'] and result['tier2_fleet_cycles'] == 0 and result['maximum_safety_slack'] == 0 and bad == 0,
        failed_gates=[key for key, value in result['gates'].items() if not value and key != 'zero_lockstep_wall_timeouts'])
    return record, result['native_timing']


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def task_hashes(path):
    bounds = task_bounds(path)
    digest, count = hashlib.sha256(), 0
    for row in rows(path / 'amr_0_native_control.jsonl', bounds['control_end_epoch_ns']):
        command = {key: row.get(key) for key in COMMAND_FIELDS}
        command['fleet_controls'] = [{key: robot.get(key) for key in ('raw_control', 'net_control', 'tier')}
                                     for robot in row.get('robots', [])]
        digest.update(encode(command))
        count += 1
    result = {'commands': {'sha256': digest.hexdigest(), 'frames': count},
        'command_cutoff_source_epoch_ns': bounds['control_end_epoch_ns'],
        'physical_cutoff_epoch_ns': bounds['physical_end_epoch_ns']}
    for robot in (0, 1):
        digest, count = hashlib.sha256(), 0
        with open_log(path / f'amr_{robot}_physics.csv') as stream:
            for row in csv.DictReader(stream):
                if int(row['stamp_ns']) > bounds['physical_end_epoch_ns']:
                    break
                fields = FAULT_PHYSICAL_FIELDS if int(row['stamp_ns']) == bounds['fault_epoch_ns'] else PHYSICAL_FIELDS
                digest.update(encode([row[key] for key in fields]))
                count += 1
        result[f'trajectory_{robot}'] = {'sha256': digest.hexdigest(), 'rows': count}
    return result

