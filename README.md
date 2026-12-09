# Job Posting Label Classifier

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/WazukiSan/job-posting-label-classifier/blob/main/job_posting_label_classifier.ipynb)

Daniel Stubblefield. Capstone project, M.S. in Artificial Intelligence and Machine Learning, University of the Cumberlands (MSAI 699).

This project reads the text of a job posting and suggests three labels a recruiter would normally fill in by hand:

- **Experience level:** Internship, Entry level, Associate, Mid-Senior level, Director or Executive
- **Education:** High school or less, Some college or associate, Bachelor's, or Graduate
- **Employment type:** Full-time, Part-time, Contract or Temporary

It is built to help a person, not replace one. Every prediction comes with a confidence score, the words that pushed the model toward its answer, and a review status. Low-confidence predictions are flagged for a person to check, and even confident ones are marked "verify source", because a high score is not proof that the posting actually states the requirement.

## How it works

- **Model:** TF-IDF text features with logistic regression, one model per label. No large language model is involved, so the model is fast, cheap to run and fully inspectable.
- **Features:** the posting's description and requirements, plus the job title for experience and employment type. The employment type model also uses a few hand-built signals, such as whether "full-time", "part-time" or "contract" appears and how many years of experience are asked for.
- **Text cleanup:** leftover web and word processor markup ("mso", "font", "margin") and the dataset's anonymized placeholders were found to carry weight during debugging, so they are stripped out.
- **Fair evaluation:** postings are split into training and test sets by company, so the model is never tested on an employer it saw during training.

## Human review design

Each label has its own confidence threshold, set at the 20th percentile of out-of-fold confidence scores on the training data. In practice that means the model answers about 80% of postings on its own and routes the least confident 20% to a person.

| Review status | Meaning |
|---|---|
| Suggested: verify source | Score is above the threshold. A person still confirms it against the posting. |
| Needs review: low score | Score is below the threshold. A person decides the label. |

"Needs review" does not mean the requirement is missing from the posting, only that the model is unsure.

## Explanations

For each prediction the notebook lists the features that moved the class score most, using linear SHAP style contributions (coefficient times the feature's distance from the training average). An additivity check confirms the contributions add back up to the model's score. These explain the model's arithmetic, not cause and effect.

Example from the saved run: for a "Senior Data Analyst" posting, changing only "full-time" to "part-time" dropped the Full-time score from .987 to .851, and the explanation shows the part-time indicator as the reason.

## Bias check

The notebook runs a controlled wording test: the same Marketing Coordinator posting with and without the word "young". Adding "young" raised the Entry level score from .370 to .428 and lowered Associate from .586 to .540. The model picked up an age-coded word and shifted toward junior roles, which is exactly the kind of behavior a person reviewing output should watch for. This is a sensitivity check, not a fairness certification.

## Results

Test set macro-F1 from the saved run in this repo (Google Colab):

| Label | Model | Test macro-F1 | Threshold | Share answered without review |
|---|---|---|---|---|
| Experience | Title-enhanced TF-IDF | .604 | .450 | 87.5% |
| Education | Baseline TF-IDF | .562 | .369 | 88.2% |
| Employment type | TF-IDF with engineered features | .591 | .780 | 80.0% |

The final capstone report recorded .604, .579 and .604. The notebook prints both sets side by side. The small gaps on education and employment type were not traced to a cause, so treat the range as the honest answer.

## Dataset

The model is trained on EMSCAD, the Employment Scam Aegean Dataset from the University of the Aegean: 17,880 job postings, of which the 17,014 genuine postings are used here (postings marked fraudulent are removed). It is available on Kaggle as `shivamb/real-or-fake-fake-jobposting-prediction`:

https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction

The data is not included in this repository. Check the dataset's license on Kaggle before reusing it. The notebook downloads it automatically with `kagglehub`, or you can download `fake_job_postings.csv` yourself and place it at `data/fake_job_postings.csv`. The notebook prints the file's SHA-256 so you can confirm it matches the run shown here (`59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60`).

## How to run

**Google Colab (easiest):** click the Open in Colab badge above, then choose Runtime > Run all. If the install cell changes package versions, choose Runtime > Restart session and Run all again. Training includes 5-fold cross validation for each label and takes a few minutes.

**Locally:**

```bash
pip install -r requirements.txt jupyter
jupyter notebook job_posting_label_classifier.ipynb
```

`requirements.txt` holds the versions the notebook pins. Note that the saved Colab run printed numpy 2.4.6, because Colab kept its own numpy after the install step.

## What I learned building it

- **Measure the right thing.** Employment type is mostly full-time, so accuracy looked fine while small classes were missed. Macro-F1 exposed that.
- **Evaluation design matters as much as the model.** Splitting by employer proxy kept the model from scoring well by memorizing repeated company boilerplate.
- **More complex is not always better.** Title features helped experience and phrase features helped employment, but a tuned education model did not beat the simpler baseline under repeated cross validation, so the baseline stayed.
- **A clear explanation is not a correct answer.** Changing "full-time" to "part-time" lowered the Full-time score but did not flip the label, and a vague posting still got a confident Entry level prediction. That is why every prediction is routed for source verification.
- **Reproducibility takes work.** Pinned versions, fixed seeds and a clean rerun caught a missing install step and a sensitivity test that changed two words instead of one.

## Limitations

- Macro-F1 around .56 to .60 means the model is wrong often enough that a person should check every label. It is a decision aid, not an automated labeler.
- Scores are not calibrated probabilities.
- Labels come from employers and are noisy. A blank label is not proof the posting says nothing.
- A vague posting can still get a confident answer. In the demo, "Join our growing team!" got Entry level at .912 even though the text states no requirement.
- The test sets were reused during development, so these numbers are not a fresh confirmation.
- EMSCAD postings are older and not tied to any one industry, so results may differ on current postings.
- English stop words remove "full" and "part", so only the engineered indicators see "full-time" and "part-time".

## Repository contents

| File | What it is |
|---|---|
| `job_posting_label_classifier.ipynb` | The full notebook with saved outputs from the final Colab run |
| `requirements.txt` | Pinned Python package versions |
| `.gitignore` | Keeps the dataset and generated files out of the repo |
