# Start here

For **Model 3**, open **Model 3 Training Data → Release 2** and train with **models → model_3 → Model 3 - Evidence Sufficiency Gate.ipynb**, which reads **model3-release-2.zip** from **My Drive → Pakistan Legal AI → Model 3 → Data**. Release 1 is the first run's data. The [evidence-sufficiency dataset guide](../docs/data/model-3-training.md) describes the packages, how the gaps are labelled, the baselines and the limitations.

For **Model 2**, open **Model 2 Training Data → Release 3** and train with **Colab → Model 2 - Legal Applicability Reranker (Release 3).ipynb**. Release 2 is the first full run's data. The [applicability dataset guide](../docs/data/model-2-training.md) describes the court-citation labels, the Release 1 pilot, the baselines and the limitations.

For **Model 1 training**, open **Model 1 Training Data → Release 1 → training.json**. The [dataset guide](../docs/data/model-1-training.md) explains the real and synthetic records, labels, source links, split policy and limitations.

For **cases decided by courts**, open **Pakistani Court Judgments → Cleaned Judgments - Version 1**. For the first custom model, open **Model 1 - Facts and Research Issues** inside that folder. The [judgment corpus guide](../docs/data/pakistan-judgments.md) explains how to read an example and which labels need legal review.

Open **Pakistani Laws → Cleaned Laws - Version 1** for the finished dataset. Open **Pakistani Laws → Cleaned Laws - Version 1 → training** when you need the three files for a model run.

| Folder | What it is for |
|---|---|
| **data** | The project's data. Start with this guide when looking for a file. |
| **Pakistani Laws** | The data prepared from the federal and provincial or territorial law archives. |
| **Cleaned Laws - Version 1** | The finished laws dataset. It includes the source list, cleaned text, duplicate checks, and the audit of what was done. |
| **training** | `train.jsonl` is for learning. `validation.jsonl` is for tuning choices during development. `test.jsonl` is for the final evaluation. These splits contain legal passages. |
| **Data Preparation Files** | The working files used to turn the source PDFs into the finished dataset. Open this folder if you are checking or rebuilding the data. |
| **Saved PDF Text** | The extracted text saved one file per PDF, so the pipeline can resume without reading and scanning each PDF again. |
| **Extraction Run …** | A saved batch of PDF text. The letters and numbers identify the source files and extraction settings used for that run. |
| **PDF Quality Check Samples** | Page images used to compare the extracted text with the original PDFs. |
| **OCR Language Files** | English and Urdu files used by the text-recognition software to read scans. |

Inside **Cleaned Laws - Version 1**, open `DATA_CARD.md` for the summary of what was cleaned, what overlapped, and which pages still need review. The original ZIPs are in your Downloads folder.
