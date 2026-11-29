import unittest

from app.predict import SPECIES_NAMES, predict


class PredictTestCase(unittest.TestCase):
    def test_prediction_returns_valid_species(self):
        result = predict([5.1, 3.5, 1.4, 0.2])
        self.assertIn(result, SPECIES_NAMES)

    def test_known_samples(self):
        self.assertEqual(predict([5.1, 3.5, 1.4, 0.2]), "Setosa")
        self.assertEqual(predict([6.7, 3.0, 5.2, 2.3]), "Virginica")


if __name__ == "__main__":
    unittest.main()
