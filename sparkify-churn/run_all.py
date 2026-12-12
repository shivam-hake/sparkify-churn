"""
run_all.py - runs the whole pipeline in order with one command:
    python run_all.py
Takes about 1 minute on a normal laptop.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import data_prep, features, eda, train, explain, predict  # noqa: E402

STEPS = [("1/6 Load + clean + label", data_prep.main),
         ("2/6 Build user features", features.main),
         ("3/6 EDA charts", eda.main),
         ("4/6 Train + tune + calibrate + evaluate", train.main),
         ("5/6 SHAP explanations", explain.main),
         ("6/6 Score all users", predict.main)]

if __name__ == "__main__":
    sys.argv = sys.argv[:1]          # predict.main uses argparse; ignore extra args
    t0 = time.time()
    for name, fn in STEPS:
        print(f"\n===== {name} =====")
        fn()
    print(f"\nAll done in {time.time() - t0:.0f}s. Open the dashboard with:  streamlit run app/app.py")
