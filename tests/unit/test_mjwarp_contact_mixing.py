"""The CUDA path refuses MuJoCo fricmix/solmix values that MuJoCo-Warp would silently ignore."""
import unittest


class ContactMixing(unittest.TestCase):
    def test_non_default_mixing_is_refused(self):
        import mujoco
        from ars.world.physics.core.assembly import require_default_mixing
        require_default_mixing(mujoco.MjModel.from_xml_string("<mujoco/>"))
        for option in ('fricmix="min"', 'fricmix="geometric"', 'solmix="series"'):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "MuJoCo-Warp ignores"):
                require_default_mixing(mujoco.MjModel.from_xml_string(f"<mujoco><option {option}/></mujoco>"))


if __name__ == "__main__":
    unittest.main()
