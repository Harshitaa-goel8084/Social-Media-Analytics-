## Insights from the synthetic run

> **Read this first.** These results come from the **synthetic** dataset (2,513 reviews after cleaning, 6 placeholder marketplaces, 2019–2026). Marketplace profiles, the festive-season delivery effect and the rating noise were **built into the generator**. Finding them again shows the pipeline works. It does **not** show anything about real companies. Scrape real reviews to get real findings.

### What the method shows
1. **Lexicons are too optimistic about reviews.** Half of the reviews are 1–2 stars (50.1%), yet VADER calls 54% of them positive. **32% of the 1–2 star reviews read as positive to VADER.** Customers who praise one thing and complain about another are counted as happy.
2. **A model trained on these reviews beats the lexicons.** On 503 held-out reviews, TF-IDF + Logistic Regression scores **macro-F1 0.73 (accuracy 0.77)**. The best lexicon, TextBlob, scores 0.52. Neutral (3-star) reviews are the hardest class for every method (best F1 for Neutral is 0.52).
3. **Aspect-based sentiment works for some aspects and not others.** Checked against the known answers, VADER gets the polarity right **97–100%** of the time for delivery, returns, quality, packaging and size. It manages only **54%** for customer support and price, and 64% for authenticity. Phrases like *"customer care only gives copy-paste replies"* or *"clearly a first copy, not original"* contain no negative words. Those aspects need a trained model or a custom lexicon.

### What the outputs would tell a manager (once the data is real)
- **Rating drivers** (`05_rating_drivers.png`): a negative mention of **delivery (−0.56★), product quality (−0.50★) or returns (−0.43★)** costs the most among frequently mentioned aspects. Praise for quality (+0.86★) and returns (+0.62★) lifts the rating most.
- **Festive-sale strain:** negative delivery mentions almost double in Oct–Nov (**9.9% vs 5.5%** of reviews). This is the simulated effect, and a real dataset would show whether sale-season logistics hurt ratings.
- **Benchmark heatmap** (`05_marketplace_benchmark.png`): net sentiment by aspect for each marketplace, to see where a competitor is weak (for example authenticity or returns).
- **No difference between one-time and repeat reviewers** (2.70★ vs 2.70★). That is an honest null result: no such effect was built in.

### Recommended actions (template for real data)
- Track **1-star share and aspect net sentiment** monthly. Star averages hide what is going wrong.
- Fix the largest negative drivers first: delivery reliability, quality checks and return rejections.
- Add sale-season courier capacity and proactive tracking updates in October and November.
