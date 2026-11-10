import unittest

from turn_and_face_the_strange.algorithms import VOGN


class TestVOGN(unittest.TestCase):
    def setUp(self):
        self.VOGN = VOGN()
        return super().setUp()

    def test_initialization(self):
        raise NotImplementedError

    def tearDown(self):
        return super().tearDown()


if __name__ == "__main__":
    unittest.main()
