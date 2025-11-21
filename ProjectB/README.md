# CSCE580 Project B: IMDB Sentiment Analysis

## Student Details
- **Name:** Aashish Jayapuram  
- **Email:** aashish@email.sc.edu
- **Course:** CSCE 580 — Fall 2025
- **Instructor:** Dr. Srivastava (TA: Pallagani V., Lakkaraju K.)  

## Project Overview
This project compares different AI approaches for sentiment analysis on the IMDB movie review dataset. I implemented and evaluated:
- Classical ML & SVM: Logistic Regression & SVM with TF-IDF
- Base DistilBERT: Pre-trained model (no fine-tuning)
- Fine-tuned DistilBERT
- GPT-2: 

## Project Structure
```bash
ProjectB/
│
├── code/
│   ├── 01_data_preprocessing.ipynb      # Data loading and preprocessing
│   ├── 02_finetune_distilbert.ipynb     # Fine-tune DistilBERT (50 points)
│   ├── 03_base_and_gpt2_comp_eval.ipynb      # Base models evaluation (60 points)
│   ├── 04_classical_ml-model.ipynb            # Classical ML models (30 points)
│   └── 05_analysis_tc_graphs.ipynb      # Analysis & test cases (180 points)
│
├── data/
│   ├── ai_testcases.md                  # AI test casesRaw 
│   ├── IMDB_dataset.csv                 # Raw IMDB 50K data
│   ├── test.csv                         # Test split (15%)
│   ├── tokenized_data.pt                # Raw IMDB 50K data
│   ├── train.csv                        # Training split (70%)
│   ├── val.csv                          # Validation split (15%)
│
├── misc/
|   └──CSCE580-Fall2025-Project_ Using LLMs for Classification on IMDB Movie Review Dataset.pdf
|
├── report/
|   └──CSCE 580 Project B Report_AJ-V1.pdf        # Questions: [50 points]
|
├── results/
│   ├── confusion_matrices/
│   │   ├── cm_base_distilbert.png
│   │   ├── cm_classical_ml_lr.png
│   │   ├── cm_classical_ml_svm.png
│   │   ├── cm_distilbert_finetuned.png
│   │   └── cm_gpt2.png
|   |
│   ├── models/
│   │   ├── classical_model.pkl                     # Saved classical models
|   |   ├── distibert_finetuned_best_model.pt       # Fine-tuned model weights
│   │   ├── tfidf_vectorizer.pkl                    # TF-IDF vectorizer
│   │
│   ├── plots/
│   │   ├── final/
│   │   |   ├── all_model_comparison.png
│   │   |   ├── all_transformer_time_comparison.png
│   │   |   ├── confusion_matrices_all.png
│   │   |   ├── distilbert_training_curves.png
|   |   |
│   │   ├── misc/
│   │   |   ├── review_length_analysis.png
│   │   |   ├── sentiment_distribution.png
│   │   |   ├── transformer_comparison.png
│   │   |   ├── transformer_time_comparison.png
│   │
│   ├── tables/
│   │   ├── final/
│   │   |   ├── ai_testcase_results.csv            
│   │   |   ├── final_model_comparison.csv
│   │   |   ├── GAICO_TC-001.csv
│   │   |   ├── GAICO_TC-002.csv
│   │   |   ├── GAICO_TC-003.csv
|   |   |
│   │   ├── misc/
│   │   |   ├── distilbert_finetuned_results.csv
│   |   |   ├── model_comparison.csv
│
└── README.md                            # This file
```

## Project Components:
**Dataset Overview** 
- IMDB 50K Movie Review Dataset
- Balanced binary sentiment labels

**Preprocessing (30 pts)**
- Cleaning, tokenization, padding
- DistilBERT-compatible input
- TF-IDF vectorization
- 70/15/15 train-val-test split

**Fine-Tuning DistilBERT (50 pts)**
- PyTorch
- Cross-entropy loss
- Learning rate scheduling
- Best model checkpoint saved

**Base Model Comparison (60 pts)**
- Base DistilBERT
- GPT-2
- Comparison metrics

**Classical ML Models (30 pts)**
- Logistic Regression
- SVM
- TF-IDF vectorizer

**Analysis & Graphs (180 pts)**
- AI test cases (GAICO)
- Accuracy & loss curves
- Confusion matrices
- Per-class metrics
- Time complexity charts

**Report Questions (50 pts)**
- Included in the PDF report.


## Deliverable
Here's where to find everything for grading 
| **Deliverable**                        | **Location**                                                                                     | **Points** |
| -------------------------------------- | ------------------------------------------------------------------------------------------------ | ---------- |
| **Preprocessing Code**                 | `/code/01_data_preprocessing.ipynb`                                                              | 30         |
| **Dataset + Train/Val/Test Splits**    | `/data/IMDB_dataset.csv`, `/data/train.csv`, `/data/val.csv`, `/data/test.csv`                   | —          |
| **Fine-Tuning DistilBERT Code**        | `/code/02_finetune_distilbert.ipynb`                                                             | 50         |
| **Fine-Tuned DistilBERT Weights**      | `/results/models/distilbert_finetuned_best_model.pt`                                             | —          |
| **Base DistilBERT + GPT-2 Evaluation** | `/code/03_base_and_gpt2_comp_eval.ipynb`                                                              | 60         |
| **Classical ML Models (LogReg/SVM)**   | `/code/04_classical_ml-model.ipynb`                                                                    | 30         |
| **Classical ML Saved Models**          | `/results/models/classical_model.pkl`, `/results/models/tfidf_vectorizer.pkl`                    | —          |
| **Analysis Notebook**                  | `/code/05_analysis_tc_graphs.ipynb`                                                              | 180        |
| **AI Test Cases (3 Required)**         | `/data/ai_testcases.md`                                                                          | 30         |
| **GAICO Test Case Results**            | `/results/tables/final/GAICO_TC-001.csv`, `...002.csv`, `...003.csv`, `ai_testcase_results.csv`  | -         |
| **Accuracy and Loss Curves**           | `/results/plots/final/distilbert_training_curves.png`                                            | 30         |
| **Confusion Matrices (All Models)**    | `/results/plots/final/confusion_matrices_all.png`                                                | 30         |
| **Precision/Recall/F1 Tables**         | `/results/plots/final/all_model_comparison.png`                                                  | 30         |
| **Performace Comparison**              | `/results/tables/final/final_model_comparisons.csv`                                              | 30         |
| **Time Complexity Comparison**         | `/results/plots/final/all_transformer_time_comparison.png`                                       | 30         |
| **Final Report (PDF)**                 | `/report/CSCE 580 Project B Report_AJ-V1.pdf`                                                    | 50         |
| **Project Instructions PDF**           | `/misc/CSCE580-Fall2025-Project_ Using LLMs for Classification on IMDB Movie Review Dataset.pdf` | —          |

**Notes** 
- The .pt and .pkl files are in .gitignore due to large file size and are not pushed to GitHub.
- All .ipynb notebooks are fully executed with outputs visible.


