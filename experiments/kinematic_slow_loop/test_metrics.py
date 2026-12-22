"""Analytical tests; these do not validate anatomical accuracy or true contacts."""

import copy
import unittest
import numpy as np

try:
    from .metrics import compute_cycle
except ImportError:
    from metrics import compute_cycle


def static_leg(n=101):
    t = np.linspace(0, 1, n)
    xy = np.tile(np.array([[0., 0.], [0., 1.], [1., 1.], [1., 2.]]), (n, 1, 1))
    return t, xy, np.ones((n, 4), dtype=bool)


class AnalyticalMetricsTests(unittest.TestCase):
    def evaluate(self, t, xy, valid, **kwargs):
        return compute_cycle(t, xy, valid, 0, 40, len(t) - 1, **kwargs)

    def test_static_right_angles_and_virtual_geometry(self):
        t, xy, valid = static_leg()
        r = self.evaluate(t, xy, valid, ground_y=4.)
        m = r['metrics']
        for prefix in ['knee', 'ankle']:
            self.assertAlmostEqual(m[f'{prefix}_angle_min_deg'], 90.)
            self.assertAlmostEqual(m[f'{prefix}_angle_max_deg'], 90.)
            self.assertAlmostEqual(m[f'{prefix}_angle_rom_deg'], 0.)
        self.assertAlmostEqual(m['virtual_length_swing_min_px'], np.sqrt(5))
        self.assertAlmostEqual(m['virtual_length_stance_max_px'], np.sqrt(5))
        self.assertAlmostEqual(m['virtual_length_stance_mean_px'], np.sqrt(5))
        self.assertAlmostEqual(m['virtual_angle_liftoff_deg'], np.degrees(np.arctan(.5)))
        self.assertAlmostEqual(m['foot_angle_touchdown_deg'], -90.)
        self.assertAlmostEqual(m['toe_height_swing_max_px'], 2.)
        self.assertAlmostEqual(m['toe_height_paper_px'], 0.)
        self.assertAlmostEqual(m['excursion_x_px'], 0.)

    def test_phase_durations_are_timestamp_differences(self):
        t, xy, valid = static_leg()
        t = 7.5 + t * 2.5
        m = self.evaluate(t, xy, valid)['metrics']
        self.assertAlmostEqual(m['cycle_duration_s'], 2.5)
        self.assertAlmostEqual(m['stance_duration_s'], 1.)
        self.assertAlmostEqual(m['swing_duration_s'], 1.5)
        self.assertAlmostEqual(m['duty_factor'], .4)

    def test_nonuniform_sampling_linear_world_motion(self):
        t, xy, valid = static_leg()
        t = t ** 1.7
        xy[:, :, 0] += 2 * t[:, None]
        xy[:, :, 1] -= 3 * t[:, None]
        r = self.evaluate(t, xy, valid, ground_y=4., max_interval_s=.1)
        m = r['metrics']
        self.assertAlmostEqual(m['excursion_x_px'], 0.)
        self.assertAlmostEqual(m['toe_swing_upward_velocity_peak_px_s'], 3.)
        self.assertAlmostEqual(m['toe_swing_downward_velocity_peak_px_s'], -3.)
        self.assertAlmostEqual(m['toe_swing_speed_peak_px_s'], np.sqrt(13))
        self.assertAlmostEqual(m['toe_height_swing_max_px'], 5.)
        # Time average of z(t)=-2+3t on [0,t_lift] is -2+1.5*t_lift.
        self.assertAlmostEqual(m['toe_height_paper_px'], 3. - 1.5 * t[40])
        np.testing.assert_allclose(r['profiles']['toe_velocity_x_px_s'], 2.)
        np.testing.assert_allclose(r['profiles']['toe_velocity_z_px_s'], 3.)
        self.assertTrue(r['quality']['toe_swing_speed_peak_px_s']['noise_sensitive'])
        self.assertFalse(r['quality']['toe_swing_speed_peak_px_s']['suitable_for_control'])

    def test_independent_sinusoidal_knee_angle(self):
        t, xy, valid = static_leg()
        desired = 90. + 30. * np.sin(2 * np.pi * t)
        radians = np.radians(180 - desired)
        xy[:, 0] = [-1, 0]
        xy[:, 1] = [0, 0]
        xy[:, 2, 0] = np.cos(radians)
        xy[:, 2, 1] = np.sin(radians)
        xy[:, 3] = xy[:, 2] + [1, 1]
        r = self.evaluate(t, xy, valid)
        np.testing.assert_allclose(r['profiles']['knee_angle_deg'], desired, atol=1e-12)
        self.assertAlmostEqual(r['metrics']['knee_angle_min_deg'], 60.)
        self.assertAlmostEqual(r['metrics']['knee_angle_max_deg'], 120.)
        self.assertAlmostEqual(r['metrics']['knee_angle_rom_deg'], 60.)
        self.assertAlmostEqual(r['metrics']['knee_flexion_peak_swing_fraction'], (.75 - .4) / .6)

    def test_swing_height_profile_has_independent_peak(self):
        t, xy, valid = static_leg()
        z = np.where(t <= .4, 0., 20 * np.sin(np.pi * (t - .4) / .6))
        xy[:, 3, 1] = 100 - z
        r = self.evaluate(t, xy, valid, ground_y=100.)
        self.assertAlmostEqual(r['metrics']['toe_height_swing_max_px'], 20.)
        self.assertAlmostEqual(r['metrics']['toe_height_paper_px'], 20.)
        self.assertAlmostEqual(r['metrics']['toe_height_peak_swing_fraction'], .5)

    def test_static_frame_translation_and_ground_translation(self):
        t, xy, valid = static_leg()
        xy[:, 3, 0] += 2 * np.sin(2 * np.pi * t)
        orig = self.evaluate(t, xy, valid, ground_y=4.)
        shifted = self.evaluate(t, xy + [13, 50], valid, ground_y=54.)
        non_invariants = ['toe_swing_z_max_px', 'toe_stance_z_mean_px']
        for name, value in orig['metrics'].items():
            if name not in non_invariants:
                self.assertAlmostEqual(value, shifted['metrics'][name], places=9, msg=name)

    def test_camera_mirror_with_forward_sign_preserves_geometry(self):
        t, xy, valid = static_leg()
        xy[:, 3, 0] += 2 * np.sin(2 * np.pi * t)
        orig = self.evaluate(t, xy, valid, ground_y=4.)
        reflected = xy.copy()
        reflected[:, :, 0] = 100 - reflected[:, :, 0]
        mirrored = self.evaluate(t, reflected, valid, ground_y=4., forward_sign=-1)
        for name, value in orig['metrics'].items():
            self.assertAlmostEqual(value, mirrored['metrics'][name], places=8, msg=name)

    def test_hip_relative_excursion_does_not_include_rigid_motion(self):
        t, xy, valid = static_leg()
        xy[:, :, 0] += 100 * t[:, None]
        m = self.evaluate(t, xy, valid)['metrics']
        self.assertAlmostEqual(m['excursion_x_px'], 0.)
        self.assertAlmostEqual(m['toe_swing_speed_peak_px_s'], 100.)

    def test_gap_invalidates_extrema_but_not_unrelated_landmarks(self):
        t, xy, valid = static_leg()
        valid[70, 1] = False
        r = self.evaluate(t, xy, valid)
        self.assertIsNone(r['metrics']['knee_angle_rom_deg'])
        self.assertIsNone(r['metrics']['ankle_angle_rom_deg'])
        self.assertAlmostEqual(r['metrics']['excursion_x_px'], 0.)
        self.assertAlmostEqual(r['metrics']['virtual_length_swing_min_px'], np.sqrt(5))
        self.assertFalse(r['quality']['knee_angle_rom_deg']['valid'])
        self.assertAlmostEqual(r['quality']['knee_angle_rom_deg']['coverage'], 100 / 101)

    def test_invalid_toe_sample_never_bridges_velocity(self):
        t, xy, valid = static_leg()
        xy[:, 3, 0] += t * 10
        valid[70, 3] = False
        r = self.evaluate(t, xy, valid)
        self.assertIsNone(r['metrics']['toe_swing_speed_peak_px_s'])
        vx = r['profiles']['toe_velocity_x_px_s']
        self.assertTrue(np.isnan(vx[69]))
        self.assertTrue(np.isnan(vx[70]))
        self.assertAlmostEqual(vx[68], 10.)
        self.assertAlmostEqual(vx[71], 10.)

    def test_nonfinite_coordinates_override_valid_mask(self):
        t, xy, valid = static_leg()
        xy[70, 1, 0] = np.nan
        r = self.evaluate(t, xy, valid)
        self.assertIsNone(r['metrics']['knee_angle_rom_deg'])
        self.assertFalse(r['profiles']['landmark_valid'][70, 1])

    def test_long_timestamp_gap_is_not_observed_motion(self):
        t, xy, valid = static_leg()
        t[70:] += .2
        r = self.evaluate(t, xy, valid)
        self.assertIsNone(r['metrics']['knee_angle_rom_deg'])
        self.assertIsNone(r['metrics']['toe_swing_speed_peak_px_s'])
        self.assertTrue(np.isnan(r['profiles']['toe_speed_px_s'][69]))
        self.assertEqual(r['metadata']['long_interval_count'], 1)

    def test_mean_can_pass_partial_coverage_but_extremum_cannot(self):
        t, xy, valid = static_leg()
        valid[20, 3] = False
        r = self.evaluate(t, xy, valid)
        m, q = r['metrics'], r['quality']
        self.assertAlmostEqual(m['virtual_length_stance_mean_px'], np.sqrt(5))
        self.assertIsNone(m['virtual_length_stance_max_px'])
        self.assertAlmostEqual(q['virtual_length_stance_mean_px']['time_coverage'], .95)
        self.assertEqual(q['virtual_length_stance_mean_px']['reason'], 'partial_observation')
        valid[20:26, 3] = False
        r = self.evaluate(t, xy, valid)
        self.assertIsNone(r['metrics']['virtual_length_stance_mean_px'])

    def test_time_weighted_mean_is_not_frame_weighted_mean(self):
        t, xy, valid = static_leg()
        t = t ** 2
        xy[:, 0] = [0, 0]
        xy[:, 3, 0] = 0
        xy[:, 3, 1] = 2 + 3 * t
        r = self.evaluate(t, xy, valid, max_interval_s=.03)
        expected = 2 + 1.5 * t[40]
        self.assertAlmostEqual(r['metrics']['virtual_length_stance_mean_px'], expected)
        self.assertGreater(abs(expected - np.mean(2 + 3 * t[:41])), .05)

    def test_imputed_knee_provenance_is_metric_specific(self):
        t, xy, valid = static_leg()
        imp = np.zeros(len(t), bool)
        imp[70:75] = True
        r = self.evaluate(t, xy, valid, knee_imputed=imp)
        self.assertAlmostEqual(r['metrics']['knee_angle_rom_deg'], 0.)
        self.assertTrue(r['quality']['knee_angle_rom_deg']['uses_imputed'])
        self.assertTrue(r['quality']['ankle_angle_rom_deg']['uses_imputed'])
        self.assertFalse(r['quality']['excursion_x_px']['uses_imputed'])
        self.assertAlmostEqual(r['quality']['knee_angle_rom_deg']['imputed_fraction'], 5 / 101)
        self.assertAlmostEqual(r['quality']['knee_angle_rom_deg']['observed_coverage'], 96 / 101)

    def test_degenerate_joint_is_missing_not_zero_degrees(self):
        t, xy, valid = static_leg()
        xy[70, 1] = xy[70, 0]
        r = self.evaluate(t, xy, valid)
        self.assertIsNone(r['metrics']['knee_angle_min_deg'])
        self.assertTrue(np.isnan(r['profiles']['knee_angle_deg'][70]))

    def test_missing_ground_is_explicit_and_paper_height_remains(self):
        t, xy, valid = static_leg()
        r = self.evaluate(t, xy, valid)
        self.assertIsNone(r['metrics']['toe_height_swing_max_px'])
        self.assertEqual(r['quality']['toe_height_swing_max_px']['reason'], 'ground_not_calibrated')
        self.assertAlmostEqual(r['metrics']['toe_height_paper_px'], 0.)
        self.assertFalse(r['metadata']['ground_calibrated'])
        self.assertFalse(self.evaluate(t, xy, valid, ground_y=np.nan)['metadata']['ground_calibrated'])

    def test_subcycle_indices_and_inputs_are_not_mutated(self):
        t, xy, valid = static_leg()
        imp = np.zeros(len(t), bool)
        originals = copy.deepcopy((t, xy, valid, imp))
        r = compute_cycle(t, xy, valid, 10, 40, 90, knee_imputed=imp)
        self.assertEqual(len(r['profiles']['time_s']), 81)
        self.assertEqual(r['metadata']['local_liftoff_index'], 30)
        self.assertAlmostEqual(r['metrics']['cycle_duration_s'], .8)
        for before, after in zip(originals, (t, xy, valid, imp)):
            np.testing.assert_array_equal(before, after)

    def test_no_biological_success_or_force_claims_are_created(self):
        r = self.evaluate(*static_leg())
        for name in r['metrics']:
            self.assertNotIn('success', name)
            self.assertNotIn('drag', name)
            self.assertNotIn('force', name)
        self.assertEqual(r['metadata']['event_status'], 'externally_supplied_unverified')


class ValidationTests(unittest.TestCase):
    def test_shapes_and_values(self):
        t, xy, valid = static_leg()
        for bad_t in [t.reshape(-1, 1), t[:2], np.ones(len(t)), np.where(t == .5, np.nan, t), t[::-1]]:
            with self.assertRaises(ValueError):
                compute_cycle(bad_t, xy, valid, 0, 40, 100)
        for bad_xy in [xy[:, :3], xy[:, :, 0], xy[:-1]]:
            with self.assertRaises(ValueError):
                compute_cycle(t, bad_xy, valid, 0, 40, 100)
        for bad_valid in [valid[:, :3], np.full(valid.shape, np.nan), np.full(valid.shape, .9)]:
            with self.assertRaises(ValueError):
                compute_cycle(t, xy, bad_valid, 0, 40, 100)

    def test_indices_and_parameters(self):
        t, xy, valid = static_leg()
        for indices in [(-1, 40, 100), (0, 0, 100), (0, 100, 100), (0, 40, 101), (0, 40., 100), (False, 40, 100)]:
            with self.assertRaises(ValueError):
                compute_cycle(t, xy, valid, *indices)
        for kwargs in [dict(forward_sign=0), dict(forward_sign=True), dict(min_coverage=0),
                       dict(min_coverage=1.1), dict(min_coverage=np.nan), dict(max_interval_s=-1),
                       dict(ground_y=[1, 2]), dict(knee_imputed=np.ones((101, 1)))]:
            with self.assertRaises(ValueError):
                compute_cycle(t, xy, valid, 0, 40, 100, **kwargs)


if __name__ == '__main__':
    unittest.main(verbosity=2)
