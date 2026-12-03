"""Synthetic callback-order/phase tests; stdlib Python 3.10, no ROS import."""

import unittest
from types import SimpleNamespace as NS

from distributed_controller.main_metadata_join import MainMetadataJoin

E = 660_000_000


def header(epoch=E):
    return NS(frame_id="world", stamp=NS(sec=epoch // 1_000_000_000, nanosec=epoch % 1_000_000_000))


def plant(robot=0, epoch=E):
    return NS(
        header=header(epoch), robot_id=robot, fleet_count=2, execution_scope=0,
        actuator_metadata_schema_version=3, memory_valid=True, memory_phase=1,
        memory_last_force_epoch_ns=epoch - 1_000_000, next_force_epoch_ns=epoch, next_force_dt_ns=1_000_000,
        reference_pre_valid=True, reference_pre_phase=1, reference_pre_epoch_ns=epoch,
        servo_reference_pre=(.0007, -.0003), motor_memory_pre_nm=(.9, .91),
        session_generation=3, session_barrier_steady_ns=10_000, source_steady_ns=20_000,
        plant_model_version=0, calibration_session_id="", calibration_profile_id="",
        independent_gain_supported=False, pointwise_supported=False, finite_supported=False,
    )


class PoisonObservation:
    def __init__(self, epoch=E):
        self.header = header(epoch)
        self.observation_scope, self.plants = 0, []

    @property
    def states(self):
        raise AssertionError("metadata join read declared observed geometry")

    @states.setter
    def states(self, _value):
        raise AssertionError("metadata join replaced declared observed geometry")

    @property
    def references(self):
        raise AssertionError("metadata join read/reran guidance")


class TestMainMetadataJoin(unittest.TestCase):
    def joined(self, *, epoch=E, enabled=True, synchronous=True):
        join = MainMetadataJoin(2, enabled=enabled, synchronous=synchronous)
        out = PoisonObservation(epoch)
        for i in range(2):
            join.remember_plant(i, plant(i, epoch))
        join.remember_observation(out)
        self.assertIs(join.pop_ready(), out)
        return join, out

    def test_default_disabled_returns_exact_original_object(self):
        join = MainMetadataJoin(2)
        out = PoisonObservation()
        self.assertIs(join.remember_observation(out), out)
        self.assertEqual(join.remember_plant(0, plant()), "disabled")
        self.assertEqual(out.plants, [])

    def test_plants_first_keeps_observed_geometry_opaque(self):
        _join, out = self.joined()
        self.assertEqual([p.robot_id for p in out.plants], [0, 1])

    def test_observation_first_waits_without_rebuilding_it(self):
        join, out = MainMetadataJoin(2, enabled=True), PoisonObservation()
        self.assertIsNone(join.remember_observation(out))
        self.assertIsNone(join.pop_ready())
        join.remember_plant(1, plant(1))
        self.assertIsNone(join.pop_ready())
        join.remember_plant(0, plant(0))
        self.assertIs(join.pop_ready(), out)

    def test_nearest_epoch_is_never_substituted(self):
        join = MainMetadataJoin(2, enabled=True)
        join.remember_observation(PoisonObservation())
        join.remember_plant(0, plant(0))
        join.remember_plant(1, plant(1, E + 20_000_000))
        self.assertIsNone(join.pop_ready())

    def test_wrong_robot_or_fleet_is_refused(self):
        join = MainMetadataJoin(2, enabled=True)
        with self.assertRaises(ValueError):
            join.remember_plant(0, plant(1))
        bad = plant(); bad.fleet_count = 3
        with self.assertRaises(ValueError):
            join.remember_plant(0, bad)

    def test_CAL_ONLY_and_support_cannot_enter(self):
        for field, value in (("execution_scope", 1), ("pointwise_supported", True), ("finite_supported", True), ("calibration_session_id", "old-cal")):
            join, bad = MainMetadataJoin(2, enabled=True), plant()
            setattr(bad, field, value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                join.remember_plant(0, bad)

    def test_missing_PRE_reference_is_refused(self):
        for field, value in (("reference_pre_valid", False), ("reference_pre_phase", 2), ("reference_pre_epoch_ns", E + 1_000_000)):
            join, bad = MainMetadataJoin(2, enabled=True), plant()
            setattr(bad, field, value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                join.remember_plant(0, bad)

    def test_gapped_force_sample_is_refused(self):
        bad = plant(); bad.memory_last_force_epoch_ns -= 1_000_000
        with self.assertRaises(ValueError):
            MainMetadataJoin(2, enabled=True).remember_plant(0, bad)

    def test_duplicate_source_is_refused(self):
        join = MainMetadataJoin(2, enabled=True)
        join.remember_plant(0, plant())
        with self.assertRaises(ValueError):
            join.remember_plant(0, plant())

    def test_stale_after_publication_is_refused(self):
        join, _out = self.joined()
        with self.assertRaises(ValueError):
            join.remember_plant(0, plant())

    def test_plant_session_change_requires_explicit_reset(self):
        join, _out = self.joined()
        bad = plant(0, E + 20_000_000); bad.session_generation += 1
        with self.assertRaises(ValueError):
            join.remember_plant(0, bad)
        join.reset()
        self.assertEqual(join.remember_plant(0, bad), "remembered")

    def test_common_wall_mismatch_is_refused(self):
        join = MainMetadataJoin(2, enabled=True)
        join.remember_observation(PoisonObservation())
        join.remember_plant(0, plant())
        bad = plant(1); bad.source_steady_ns += 1
        join.remember_plant(1, bad)
        with self.assertRaises(ValueError):
            join.pop_ready()

    def test_async_keeps_distinct_source_walls(self):
        join = MainMetadataJoin(2, enabled=True, synchronous=False)
        out = PoisonObservation(); join.remember_observation(out)
        join.remember_plant(0, plant())
        bad = plant(1); bad.source_steady_ns += 1
        join.remember_plant(1, bad)
        self.assertIs(join.pop_ready(), out)
        self.assertNotEqual(out.plants[0].source_steady_ns, out.plants[1].source_steady_ns)

    def test_empty_model_token_remains_empty(self):
        _join, out = self.joined()
        self.assertEqual([p.plant_model_version for p in out.plants], [0, 0])
        self.assertTrue(all(not p.pointwise_supported and not p.finite_supported for p in out.plants))

    def test_model_tokens_cannot_disagree(self):
        join = MainMetadataJoin(2, enabled=True)
        join.remember_observation(PoisonObservation())
        join.remember_plant(0, plant())
        bad = plant(1); bad.plant_model_version = 1
        join.remember_plant(1, bad)
        with self.assertRaises(ValueError):
            join.pop_ready()

    def test_capacity_does_not_silently_discard_missing_source(self):
        join = MainMetadataJoin(2, enabled=True, capacity=1)
        join.remember_observation(PoisonObservation())
        with self.assertRaises(ValueError):
            join.remember_observation(PoisonObservation(E + 20_000_000))

    def test_expiration_uses_supplied_original_age_boundary(self):
        join = MainMetadataJoin(2, enabled=True)
        join.remember_observation(PoisonObservation())
        self.assertEqual(join.expire_before(E), ())
        self.assertEqual(join.expire_before(E + 1), (E,))
        self.assertIsNone(join.pop_ready())
        with self.assertRaises(ValueError):
            join.remember_plant(0, plant())

    def test_metadata_refusal_does_not_latch_future_original_payloads(self):
        join = MainMetadataJoin(2, enabled=True)
        old = PoisonObservation(); join.remember_observation(old)
        join.remember_plant(0, plant())
        bad = plant(1); bad.plant_model_version = 1
        join.remember_plant(1, bad)
        with self.assertRaises(ValueError):
            join.pop_ready()
        self.assertIs(join.discard(E), old)
        self.assertEqual(old.plants, [])
        future = PoisonObservation(E + 20_000_000)
        join.remember_observation(future)
        for i in range(2):
            join.remember_plant(i, plant(i, E + 20_000_000))
        self.assertIs(join.pop_ready(), future)

    def test_shared_aid_has_no_method_switch(self):
        packets = [self.joined()[1] for _method in ("Full", "Poly-CBF", "Shape-Aware DMPC")]
        self.assertEqual([[p.servo_reference_pre for p in out.plants] for out in packets], [[(.0007, -.0003)] * 2] * 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
