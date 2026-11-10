import unittest

from turn_and_face_the_strange.algorithms import VCL


class TestVCL(unittest.TestCase):
    def setUp(self):
        self.VCL = VCL()
        return super().setUp()

    def test_initialization(self):
        raise NotImplementedError

    def tearDown(self):
        return super().tearDown()


if __name__ == "__main__":
    unittest.main()
