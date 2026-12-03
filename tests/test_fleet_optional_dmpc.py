"""Full/affine deployments must run with CasADi absent, including real entrypoints."""

import json
import subprocess
import sys
from pathlib import Path

from tests.method_fixtures import METHOD_FIXTURES

ROOT = Path(__file__).resolve().parents[1]
BLOCK_CASADI = """
import importlib.abc
import sys

class MissingCasadi(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'casadi' or fullname.startswith('casadi.'):
            raise ModuleNotFoundError('CasADi is absent in this deployment', name=fullname)

sys.meta_path.insert(0, MissingCasadi())
"""


def fresh_process(script):
    result = subprocess.run(
        [sys.executable, "-c", BLOCK_CASADI + script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout)


def test_legacy_ros_local_filter_does_not_import_fleet_or_casadi():
    result = fresh_process("""
import json
from pathlib import Path
import numpy as np

class MissingFleet(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'python_sim.benchmarks.fleet':
            raise ModuleNotFoundError('Fleet runner is not loaded for legacy configs', name=fullname)

sys.meta_path.insert(0, MissingFleet())
sys.path.insert(0, str(Path.cwd() / 'ros2_gazebo_ws/src/distributed_controller'))
from distributed_controller.runtime import LocalFilter, load_config
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State

config = load_config('ros2_gazebo_ws/src/distributed_controller/config/exp1.json')
local = LocalFilter(config, 0)
states = [State(*row) for row in config['scenario']['initial_states']]
net, metrics = local.solve(states, [MotionMode.CRUISE] * 2, np.zeros((2, 2)), 0.5)
assert np.isfinite(net).all() and metrics['algebraic_feasible']
assert 'python_sim.benchmarks.fleet' not in sys.modules
assert 'casadi' not in sys.modules
print(json.dumps({'legacy': True, 'method': metrics['method']}))
""")
    assert result == {"legacy": True, "method": None}


def test_named_full_and_affine_baselines_work_without_the_optional_planner_dependency():
    result = fresh_process("""
from tests.method_fixtures import METHOD_FIXTURES

import json
import math
from pathlib import Path
import numpy as np
from python_sim.benchmarks import fleet
from python_sim.benchmarks.world import CorridorWorld

names = ['full_v3_core', 'full_rollback_core', 'full_sampled_core', 'full_route_core',
         'full_sampled_route_core', 'poly_cbf', 'disk_hocbf', 'nh_orca']
for name in names:
    controller = fleet.make_controller({}, CorridorWorld(-4, 4, 3), 2, METHOD_FIXTURES[name])
    assert controller is not None
assert 'python_sim.baselines.dmpc' not in sys.modules
assert 'casadi' not in sys.modules

sys.path.insert(0, str(Path.cwd() / 'ros2_gazebo_ws/src/distributed_controller'))
from distributed_controller.runtime import LocalFilter, load_config
from python_sim.core.sqrt_stopping_automaton import MotionMode
from python_sim.dynamics.diff_drive_2nd_order import State
config = load_config('ros2_gazebo_ws/src/distributed_controller/config/exp1.json')
config['method'] = {'name': 'full_sampled_route_core', **METHOD_FIXTURES['full_sampled_route_core']}
local = LocalFilter(config, 0)
states = [State(*row) for row in config['scenario']['initial_states']]
net, metrics = local.solve(states, [MotionMode.CRUISE] * 2, np.zeros((2, 2)), 0.5)
assert np.isfinite(net).all() and metrics['algebraic_feasible']

for name in ['full_rollback_core', 'full_sampled_route_core']:
    result = fleet.run_trial({
        'common': {'clearance_budget': {}},
        'method': {'name': name, **METHOD_FIXTURES[name]},
        'scenario': {
            'name': 'optional_dependency_probe',
            'world': {'type': 'corridor', 'x_min': -4, 'x_max': 4, 'width': 3},
            'initial_states': [[-1.5, -0.4, 0, 0, 0], [1.5, 0.4, math.pi, 0, 0]],
            'goals': [[1.5, -0.4, 0], [-1.5, 0.4, math.pi]],
            'cruise_speed': 0.3, 'max_time': 0.04,
            'priorities': {'mode': 'uniform', 'value': 0.5},
            'stagnation_window_s': 1.0, 'stagnation_position_span_m': 0.01,
            'stagnation_goal_progress_m': 0.01, 'review_metrics': True,
        },
    })
    assert result.summary['control_steps'] == 2
    assert result.summary['failure'] is None
    assert 'dmpc_replanning' not in result.arrays
assert 'python_sim.baselines.dmpc' not in sys.modules
assert 'casadi' not in sys.modules

try:
    fleet.make_controller({}, CorridorWorld(-4, 4, 3), 2, METHOD_FIXTURES['dmpc'])
except ModuleNotFoundError as error:
    assert error.name == 'casadi'
else:
    raise AssertionError('DMPC must require its native dependency rather than replace the planner')
print(json.dumps({'constructed_methods': names, 'named_ros': True, 'dmpc_requires_casadi': True}))
""")
    assert result["named_ros"] and result["dmpc_requires_casadi"]
    assert len(result["constructed_methods"]) == 8


def test_native_dmpc_review_diagnostics_keep_the_original_replanning_frequency():
    import math

    import numpy as np

    from python_sim.benchmarks import fleet

    result = fleet.run_trial(
        {
            "common": {"clearance_budget": {}},
            "method": {"name": "dmpc_core", **METHOD_FIXTURES["dmpc_core"]},
            "scenario": {
                "name": "native_dmpc_diagnostics_probe",
                "world": {"type": "corridor", "x_min": -4, "x_max": 4, "width": 3},
                "initial_states": [[-1.5, -0.4, 0, 0, 0], [1.5, 0.4, math.pi, 0, 0]],
                "goals": [[1.5, -0.4, 0], [-1.5, 0.4, math.pi]],
                "cruise_speed": 0.3,
                "max_time": 0.12,
                "priorities": {"mode": "uniform", "value": 0.5},
                "stagnation_window_s": 1.0,
                "stagnation_position_span_m": 0.01,
                "stagnation_goal_progress_m": 0.01,
                "review_metrics": True,
            },
        }
    )
    assert result.summary["control_steps"] == 6 and result.summary["failure"] is None
    np.testing.assert_array_equal(
        result.arrays["dmpc_replanning"], [True, False, False, False, False, True]
    )
    assert result.arrays["dmpc_attempted_residuals"].shape == (6, 2, 11)
    assert result.arrays["dmpc_applied_residuals"].shape == (6, 2, 11)
    assert result.arrays["dmpc_solver_status"].shape == (6, 2)
