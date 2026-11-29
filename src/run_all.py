"""Run the whole pipeline: cleaning -> EDA -> experiments -> demo."""
import data_prep
import eda
import evaluate
import powerbi_export

if __name__ == "__main__":
    data_prep.main()
    eda.run()
    evaluate.main()
    powerbi_export.main()
