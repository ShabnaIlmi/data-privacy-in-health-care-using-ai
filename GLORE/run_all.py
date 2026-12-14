import warnings
import common
import glore
import run_edin
import run_eicu
import run_uci

if __name__ == "__main__":
    warnings.simplefilter("default", glore.GloreWarning)
    cfg = common.load_config()
    print("=== Part 1: eICU-CRD Demo -> results/eicu/ ===")
    run_eicu.run(cfg, verbose=False)
    # the all-features eICU run is separate: python run_eicu_all_features.py
    print("=== Part 2: UCI Heart Disease -> results/uci/ ===")
    run_uci.run(cfg, verbose=False)
    print("=== Part 3: Edinburgh MI (paper reproduction) -> results/edinburgh/ ===")
    run_edin.run(cfg, verbose=False)
    print("done")
