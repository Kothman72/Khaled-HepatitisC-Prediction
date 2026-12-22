import unittest

import pandas as pd

from model import CLASSES, FEATURES, NUMERIC_FEATURES, prepare_data, prepare_patient, train_and_evaluate


def sample_data():
    rows = []
    labels = ["0=Blood Donor", "0s=suspect Blood Donor", "1=Hepatitis", "2=Fibrosis", "3=Cirrhosis"]
    for group, label in enumerate(labels):
        for index in range(10):
            row = {feature: float(group * 10 + index + 1) for feature in NUMERIC_FEATURES}
            row.update(Category=label, Sex="f" if index % 2 else "m")
            rows.append(row)
    rows[0]["ALB"] = None
    rows[1]["Sex"] = None
    return pd.DataFrame(rows)


class ModelTests(unittest.TestCase):
    def test_training_evaluation_and_missing_prediction_values(self):
        result = train_and_evaluate(sample_data())
        self.assertEqual((result["train_size"], result["test_size"]), (40, 10))
        self.assertEqual(result["confusion"].values.sum(), 10)
        self.assertTrue((result["confusion"].sum(axis=1) == 2).all())
        patient = prepare_patient({"Age": "45", "ALT": "30", "Sex": ""})
        self.assertEqual(list(patient.columns), FEATURES)
        self.assertIn(result["model"].predict(patient)[0], CLASSES)
        self.assertAlmostEqual(result["model"].predict_proba(patient).sum(), 1)

    def test_validation_rejects_bad_datasets(self):
        data = sample_data()
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            prepare_data(data.drop(columns="AST"))
        data.loc[0, "Category"] = "unknown"
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            prepare_data(data)
        data = sample_data()
        data = data[data["Category"] != "3=Cirrhosis"]
        with self.assertRaisesRegex(ValueError, "at least two"):
            prepare_data(data)
        data = sample_data()
        data.loc[0, "ALT"] = -1
        with self.assertRaisesRegex(ValueError, "non-negative"):
            prepare_data(data)

    def test_patient_validation(self):
        for values in [
            {"Age": "40"},
            {"Age": "nan", "ALT": "1"},
            {"Age": "40", "ALT": "inf"},
            {"Age": "40", "ALT": "-1"},
            {"Age": "40", "ALT": "bad"},
        ]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                prepare_patient(values)


if __name__ == "__main__":
    unittest.main()
