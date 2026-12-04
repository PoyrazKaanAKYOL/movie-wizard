"""Run the whole pipeline: cleaning -> EDA -> experiments -> demo."""
import data_prep
import eda
import evaluate
import powerbi_export
import scale_check

if __name__ == "__main__":
    data_prep.main()
    eda.run()
    evaluate.main()
    powerbi_export.main()
    scale_check.main()   # needs data/raw/ml-1m (not redistributable)
