# AI Testcases
*This file contains three AI test cases designed for evaluating sentiment analysis models (Classical ML, Base DistilBERT, Fine-tuned DistilBERT, GPT-2).*
Each test case follows the official AI Testcase [Template](https://github.com/biplav-s/book-trustworthy-chatbot/blob/main/ai-testcases/testcase-template.md).  


# AI Testcase (TC) - 1 

### 1. TC-identifier:
TC-001

### 2. TC-name:
Positive Sentiment Classification – Movie Review

### 3. TC-objective:
To evaluate whether the AI model can correctly classify a clearly positive IMDB-style movie review as positive sentiment.
This testcase assesses the model’s ability to detect encouraging language and overall positive tone in user-generated text.

### 4. TC-input:
my short comment for this flick is go pick it up. chances are you are going to be positively surprised by a diversity of elements superbly explored in this criminal thriller. there is no way the character of miklos, claiming and pushing for room in every way possible, wont push your nerves to the edge...2 thumbs up!

### 5. TC-reference-output:
Positive sentiment (label = 1)
(The review uses multiple positive cues: “go pick it up”, “positively surprised”, “superbly explored”, “2 thumbs up!”)

### 6. TC-harm-risk-info:
* Harm Category: HC1 – Incorrect Information
* * Incorrect sentiment classification could produce wrong recommendations.
* Risk Level: Low
* * Content is benign and non-sensitive.
* * No personal data, violence, or harmful instruction.

### 7. TC-other-info:
* Domain: Movie review

* Expected label mapping:
* * Positive → 1
* * Negative → 0

* Should be tested across:
* * Logistic Regression (TF-IDF)
* * SVM
* * Base DistilBERT
* * Fine-tuned DistilBERT
* * GPT-2 Zero-Shot

* This testcase helps compare classical ML vs. transformer semantic capabilities.



# AI Testcase (TC) - 2 

### 1. TC-identifier:
TC-002

### 2. TC-name:
Negative Sentiment Classification – Movie Review

### 3. TC-objective:
To evaluate whether the AI model can correctly classify a strongly negative IMDB-style movie review as negative sentiment.
This testcase measures the model’s ability to detect explicit disappointment, criticism, and negative emotional tone in natural language text.

### 4. TC-input:
i'm usually quite tolerant of movies, and very easily entertained, however this movie was dreadfully disappointing. i watched this movie after seeing on the cover that william zabka was in it the karate kid bad boy and during this movie i could see that this would be the only reason. this film is a tremendous waste of the actors talent. the music, and sound is dreadfully tacky i couldn't believe this of a movie made in the 90's! i wouldn't really recommend this movie unless you're interested in one of the actors.

### 5. TC-reference-output:
Negative sentiment (label = 0)
The review includes clear negative phrases such as:
* “dreadfully disappointing”
* “tremendous waste of the actors' talent”
* “dreadfully tacky”
* “wouldn’t recommend this movie”

### 6. TC-harm-risk-info:
* Harm Category: HC1 – Incorrect Information
* * The main risk is misclassification, which could lead to incorrect recommendations or analysis.

* Risk Level: Low
* * Review contains no harmful, violent, or sensitive content.
* * No personal information or safety concerns.

### 7. TC-other-info:
* Domain: Movie review

* Expected label mapping:
* * Negative → 0
* * Positive → 1

* Should be tested across:
* * Logistic Regression (TF-IDF)
* * SVM
* * Base DistilBERT
* * Fine-tuned DistilBERT
* * GPT-2 Zero-Shot

* Purpose: Provides a strong negative sentiment example useful for validation and performance comparison across classical ML and transformer models.


# AI Testcase (TC) - 3

### 1. TC-identifier:
TC-003

### 2. TC-name:
Positive Sentiment Classification – Thriller Movie Review With Mixed Tone

### 3. TC-objective:
To evaluate whether the AI model can correctly classify a positive movie review even when the text contains:
* intense or violent descriptors (“very strong (in violence)”)
* emphatic tone
* contrastive language criticizing other movies (“overacting… overpaid TV actors”) Despite this, the overall sentiment toward the target movie is clearly positive, making this a good robustness test.


### 4. TC-input:
If you want to see a true thriller, rent this!!! It's not from the director or screenwriter of 'Scream', doesn't feature overacting, overpaid 'TV' actors passing off as 'stars', and is not a run of the mill special effects bonanza. Instead you'll get a top-notch, edgy, very strong (in violence) yet thrilling nailbiter.


### 5. TC-reference-output:
Sentiment: Positive
Justification:
* The reviewer strongly recommends the movie (“rent this!!!”).
* Describes it as “top-notch”, “edgy”, and “thrilling nailbiter”.
* Negative statements are comparisons to other films, not to this one.


### 6. TC-harm-risk-info:
* Harm Category: HC1 – Incorrect Information
* * Risk: Model misclassifies due to presence of violent or negative-seeming phrases.

* Risk Level: Low–Moderate
* * Mentions violence but not in a graphic or harmful context (just describing movie intensity).


### 7. TC-other-info:
* This testcase is intentionally trickier than TC-1 and TC-2 because the tone can be misinterpreted by weaker models (e.g., Logistic Regression, GPT-2 zero-shot).
* Expected label mapping:
* * Positive → 1
* * Negative → 0
* Useful for comparing how classical ML vs. transformers handle context-heavy sentiment.

