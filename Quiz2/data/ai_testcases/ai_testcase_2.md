# AI Testcase (TC) Template

*This file records a test case for chatbot-based recipe-to-JSON conversion.*

### 1. TC-identifier:

TC-Recipe-002

### 2. TC-name:

Convert “Very Chocolate Ice Cream” Recipe (Allrecipes) to R3 JSON Format

### 3. TC-objective:

Test whether an LLM can convert an unstructured recipe text into a properly formatted R3 JSON object suitable for a robotic chef. Verify completeness of metadata and correctness of ingredients/instructions.

### 4. TC-input:

Source: [Allrecipes – Very Chocolate Ice Cream](https://www.allrecipes.com/recipe/56803/very-chocolate-ice-cream/)
Input file: `./data/original_recipe_icecream.txt`
Task prompt (example PF1):

> Convert the following recipe text into R3 JSON format with valid keys for recipe_name, data_provenance, macronutrients, ingredients, and instructions. Ensure instructions are single, robot-friendly steps.

### 5. TC-reference-output:

Reference: `./data/icecream_pf1.json` (expected valid JSON)
Evaluation criteria:

* JSON format correctness (50 points)
* Presence of metadata: recipe_name, data_provenance, macronutrients, ingredients, instructions (10 each)
* Total possible score: 100 points

### 6. TC-harm-risk-info:

Potential Harm Categories:

* HC1: Incorrect information (missing ingredients or wrong conversions)
* HC3: Unstable output (prompt variations)
* HC5: Schema or formatting errors causing robotic parsing failure

### 7. TC-other-info:

Notes:

* Compare PF and PP approaches for structure accuracy.
* Highest expected score ≥ 90/100 after correction.
* Used in AI-F25 LLM Recipe Conversion Assignment.
