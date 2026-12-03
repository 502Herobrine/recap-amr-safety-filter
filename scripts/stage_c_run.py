"""One diagnostic task with an independent live stop observer; no controller edits."""
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from python_sim.benchmarks.world import rectangle_distance, rectangle_vertices
from python_sim.core.smooth_sat_cbf import Rectangle
from distributed_controller.stage_c_execution import trip

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('live_diagnostic', ROOT / 'scripts/run_stage3_diagnostic.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
output = Path(sys.argv[sys.argv.index('--output') + 1])
method = sys.argv[sys.argv.index('--method') + 1]
config = json.loads(Path(sys.argv[sys.argv.index('--config') + 1]).read_text())
width = config['scenario']['world']['width']
shape = Rectangle(.5, .3)
radius = math.hypot(shape.radius, .25)
stop_record = None


def stop(reason, epoch_ns, **details):
    global stop_record
    if stop_record is None:
        stop_record = {'reason': reason, 'epoch_ns': epoch_ns, **details}
        (output / 'live_stop_violation.json').write_text(json.dumps(stop_record, indent=2) + '\n')
    if method == 'full':
        runner.STOP = True
        if 'STAGE_C_BATCH_STOP' in os.environ:
            trip(Path(os.environ['STAGE_C_BATCH_STOP']), {'task': output.name, **stop_record})


original = runner.DIAGNOSTIC.PhysicsRecords


class GuardedPhysics(original):
    def __init__(self, goals=None):
        super().__init__(goals)
        self.guard_previous = None
        self.guard_minimum = math.inf

    def add_batch(self, robot, rows):
        combined = dict(self.pending[robot])
        combined.update((runner.DIAGNOSTIC.epoch(row), row) for row in rows)
        other = self.pending[1 - robot]
        common = sorted(combined.keys() & other.keys())
        if common:
            pairs = [[combined[t], other[t]] if robot == 0 else [other[t], combined[t]] for t in common]
            for t, pair in zip(common, pairs):
                for i, row in enumerate(pair):
                    if sum(float(row[key]) for key in ('body_contacts', 'peer_contacts', 'wall_contacts')):
                        stop('physical_contact', t, robot_id=i)
            if method == 'full':
                poses, quats, xyz = [], [], []
                for i in (0, 1):
                    q = np.array([[float(row[i][k]) for k in ('qx', 'qy', 'qz', 'qw')] for row in pairs])
                    x, y, z, w = q.T
                    theta = np.arctan2(2 * (w*z+x*y), 1-2*(y*y+z*z))
                    poses.append(np.array([[float(row[i]['x']), float(row[i]['y']), a] for row, a in zip(pairs, theta)]))
                    quats.append(q)
                    xyz.append(np.array([[float(row[i][k]) for k in ('x', 'y', 'z')] for row in pairs]))
                padding = [2*radius*np.sqrt(np.maximum(0, 1-(abs(q[:, 2]*np.sin(p[:, 2]/2)+q[:, 3]*np.cos(p[:, 2]/2)))**2))
                           for q, p in zip(quats, poses)]
                gaps = rectangle_distance(poses[0], poses[1], shape, shape) - padding[0] - padding[1]
                walls = [width/2 - np.max(np.abs(rectangle_vertices(p, shape)[:, :, 1]), axis=1) - pad
                         for p, pad in zip(poses, padding)]
                clearances = np.column_stack([gaps, *walls])
                bounds = clearances.copy()
                old = self.guard_previous
                for index, t in enumerate(common):
                    if old is not None:
                        travels = [np.linalg.norm(xyz[i][index]-old['xyz'][i])+radius*2*math.acos(
                            min(1., abs(float(np.dot(quats[i][index], old['quats'][i]))))) for i in (0, 1)]
                        bounds[index] = np.minimum(old['clearance'], clearances[index]) - np.array([sum(travels), *travels])/2
                    old = {'xyz': [a[index] for a in xyz], 'quats': [q[index] for q in quats], 'clearance': clearances[index]}
                    value = float(np.min(bounds[index]))
                    self.guard_minimum = min(self.guard_minimum, value)
                    if value < .02:
                        stop('full_true_swept_clearance_below20mm', t, lower_bound_m=value)
                        break
                self.guard_previous = old
        super().add_batch(robot, rows)


runner.DIAGNOSTIC.PhysicsRecords = GuardedPhysics
original_add = runner.NativeTaskCompletion.add
first_rejection = None


def control_add(self, row):
    global first_rejection
    if method == 'full':
        t = row.get('source_epoch_ns', -1)
        if row.get('robots') and row.get('original_candidate_qualified') is not True:
            first_rejection = t if first_rejection is None else first_rejection
        if first_rejection is not None and t >= first_rejection and row.get('motion_published'):
            stop('full_motion_after_unqualified_certificate', t, first_rejection_ns=first_rejection)
    return original_add(self, row)


runner.NativeTaskCompletion.add = control_add
raise SystemExit(runner.main())
