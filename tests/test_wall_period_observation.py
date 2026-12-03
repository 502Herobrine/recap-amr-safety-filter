"""Fresh wall observation retains the full projected hold certificate."""

import numpy as np
import pytest

from python_sim import acceleration
from python_sim.benchmarks import fleet
from python_sim.benchmarks.world import CorridorWorld, held_plane_clearance_bound, rectangle_vertices
from python_sim.core.clearance_budget import apply_clearance_budget
from python_sim.core.smooth_sat_cbf import corner_wall_constraints
from python_sim.core.sqrt_stopping_automaton import MotionMode, net_input_box
from python_sim.dynamics.diff_drive_2nd_order import DifferentialDrive, State


@pytest.mark.parametrize("compiled", [False, True])
def test_fresh_position_draw_uses_projected_period_without_refunding_rho(monkeypatch, compiled):
    monkeypatch.setattr(acceleration, "ENABLED", compiled)
    config = {
        "common": apply_clearance_budget({
            "clearance_budget": {"rho_m": .001},
            "braking": {"a_eff": .5, "k2": 2.},
        }),
        "scenario": {
            "world": {"type": "corridor", "x_min": -5., "x_max": 5., "width": 1.38},
            "initial_states": [[-3., -.3, 0., 0., 0.], [3., .3, np.pi, 0., 0.]],
            "goals": [[3., -.3, 0.], [-3., .3, np.pi]],
        },
        "method": {"name": "full_local_static_core", **fleet.METHODS["full_local_static_core"]},
    }
    controller = fleet.make_controller(config["common"], CorridorWorld(-5., 5., 1.38), 2,
                                       fleet.method_options(config["method"]))
    states = [
        State(-1.6404700948157123, -.2835616498863991, -.1808537091085569,
              .29579129141393895, .11820741688547783),
        State(1.6314167029910576, .27427048375109775, 2.9414503679149555,
              .29994617191823, .13225649624934074),
    ]
    snapshot = controller.constraints(states, [MotionMode.CRUISE] * 2, observation_epoch=210)
    assert np.all(snapshot.static_support_nonempty)
    assert controller.wall_sampling.reserve == .0005
    wall = next(w for w in controller.walls if w.normal[1] == -1)
    legacy, h, *_ = corner_wall_constraints(
        states[0], controller.drives[0], wall, controller.shapes[0],
        controller.geometry, controller.braking, sampling=controller.wall_sampling,
        net_box=net_input_box(states[0], MotionMode.CRUISE, controller.drives[0], controller.stopping),
    )
    assert h < 0
    assert any(snapshot.boxes[0].support(row.normal) + row.offset < -1 for row in legacy[4:])
    certificate = snapshot.static_cycle_certificates[0, wall.label].certificate
    assert certificate.admissible
    assert len(certificate.rows) == 4
    for row in certificate.rows:
        # Period clearance is delta_req + rho, with only delta_num returned.
        corner = controller.shapes[0].corner(states[0].q, row.corners[0])
        expected = wall.offset - wall.normal @ corner - .021
        assert row.h == pytest.approx(expected, abs=1e-14)


def test_plane_interpolation_bound_covers_independent_continuous_vertex_motion():
    from scipy.integrate import solve_ivp

    from python_sim.core.smooth_sat_cbf import Rectangle

    shape, world, drive = Rectangle(), CorridorWorld(-5., 5., 1.38), DifferentialDrive()
    rng = np.random.default_rng(210)
    for _ in range(32):
        state = State(0., -.2, rng.uniform(-.3, .3), rng.uniform(-.1, .6), rng.uniform(-.5, .5))
        net = rng.uniform([-.5, -.5], [.5, .5])
        step = drive.step(state, drive.raw_control(state.nu, net), .02, 10)

        def rhs(_time, x):
            return [x[3] * np.cos(x[2]), x[3] * np.sin(x[2]), x[4], *net]

        truth = solve_ivp(rhs, [0., .02], state.as_array(), method="DOP853",
                          rtol=2e-13, atol=2e-14, t_eval=np.linspace(0., .02, 1001))
        assert truth.success
        vertices = rectangle_vertices(truth.y[:3].T, shape)
        exact = min(np.min(wall.offset - vertices @ wall.normal) for wall in world.walls)
        bound = held_plane_clearance_bound(step, world, shape)
        assert bound <= exact + 2e-12
