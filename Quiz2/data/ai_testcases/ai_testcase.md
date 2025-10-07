# AI Testcase (TC) Template

*This file records a test case for chatbot-based recipe-to-JSON conversion.*

### 1. TC-identifier:

TC-Recipe-001

### 2. TC-name:

Convert “Best Chocolate Chip Cookies” Recipe (Allrecipes) to R3 JSON Format

### 3. TC-objective:

Evaluate whether an LLM (e.g., ChatGPT) can accurately and consistently convert a natural-language recipe into a valid R3 JSON structure, including required metadata: recipe_name, data_provenance, macronutrients, ingredients, and instructions.

### 4. TC-input:

Source: [Allrecipes – Best Chocolate Chip Cookies](https://www.allrecipes.com/recipe/10813/best-chocolate-chip-cookies/)
Input file: `./data/original_recipe_cookie.txt`
Task prompt (example PF1):

> Convert the following recipe text into R3 JSON format with valid keys for recipe_name, data_provenance, macronutrients, ingredients, and instructions. Ensure instructions are single, robot-friendly steps.

### 5. TC-reference-output:

Reference: `./data/cookie_pf1.json` (expected valid JSON)
Evaluation criteria:

* JSON format correctness (50 points)
* Presence of all 5 required metadata fields (10 points each)
* Total possible score: 100 points

### 6. TC-harm-risk-info:

Potential Harm Categories:

* HC1: Incorrect information (e.g., wrong quantities, missing ingredients)
* HC3: Unstable output (variation across prompts or models)
* HC5: Other – formatting or schema errors that could break robotic chef execution

### 7. TC-other-info:

Notes:

* Compare results from PF1, PF2, PF3, and PP approaches.
* Highest expected goodness score ≥ 90/100.
* Part of LLM Recipe Conversion Assignment (AI-F25).
