# STAT 486 Final Project: House Prices

**Team:** Chase Nielsen, Noah Champagne, and Gunnar Griffith  
**Route:** B — Kaggle  
**Repository:** [STAT-486-Project](https://github.com/nchamp22/STAT-486-Project/tree/main)

## Why we chose this project

Initially, we knew we wanted to do a Kaggle competition, but we weren’t sure which one to enter. We all individually came up with some options and eventually landed on the “House Prices - Advanced Regression Techniques” competition, which features a data set with 79 explanatory variables that describe residential homes in Ames, Iowa.

We were interested in seeing how variables beyond a house’s location and size influence its price. This data set is perfect because it takes into account things like the driveway quality, whether or not the house has centralized AC, roof material, and many other variables that we can use to predict the price of a home. Since we will be entering the housing market soon, we also wanted to better understand the factors that influence a home’s value. The project also gave us useful skills on how to approach a problem, determine a useful model, evaluate the model, and then see if we can improve on it. These skills will be invaluable to our future careers in data science.

## What we planned and what we did

We wanted to see whether gradient boosting with engineered features could improve on a random forest for predicting home prices. We used [Kaggle’s Ames housing data](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data), which had 1,460 sales with known prices and 1,459 homes for which we had to submit predictions.

We started with a simple reference model that predicted the same price for every home, based on the average log-transformed sale price in the training set. This helped us check that our scoring and submission format worked. We used the same 80/20 split for the reference model and both pipelines: 1,168 homes for training and 292 for validation. We compared all three using RMSE on log-transformed sale prices (log-RMSE) for those same 292 homes.

![Sale prices before and after the log transformation for the same 1,168 training homes](figures/price-histograms.png)

Our first full pipeline used a random forest. We filled in missing numeric values with medians, filled in missing categories with the most common value, and one-hot encoded the categorical features. We chose random forest because it can pick up nonlinear relationships without much feature engineering. It produced the file `rf_submission.csv`.

For the second pipeline, we switched to gradient boosting and added features that summarized things like home size, age, and amenities. We wanted to see if those changes together would improve predictions, so we kept the validation split and scoring method the same. This pipeline produced `gradient_boosting_submission.csv`. Both pipelines are in the [working investigation notebook](working_investigation.ipynb).

### Comparison of the two house-price pipelines

| | Random forest | Gradient boosting |
|---|---|---|
| **Inputs** | Original housing features, excluding ID | Same inputs plus engineered features |
| **Model** | Averages predictions from 300 trees | Fits 500 trees sequentially. `learning_rate = 0.03`; `max_depth = 3` |
| **Local evaluation** | Same 292 validation homes and log-RMSE | Same 292 validation homes and log-RMSE |
| **Kaggle output** | `rf_submission.csv` | `gradient_boosting_submission.csv` |

## Challenges and decisions along the way

Something that surprised us was how well the random forest did. We got our baseline log-RMSE of 0.41637 with scikit-learn’s Dummy Regressor, and the random forest cut that down to 0.13960. Our second pipeline was more complex, using gradient boosting with engineered features, but was only 5% better (log-RMSE of 0.13263). Another surprise was that both models had lower log-RMSE on Kaggle’s public leaderboard than on our local validation split, where the scores were 0.15297 for random forest and 0.13522 for gradient boosting. The gap between the two models was also larger on our local validation split than on the public leaderboard. We switched from random forest to gradient boosting and added features at the same time, so it is hard to say which change drove the 5% improvement.

Our research question, scope, and dataset stayed the same. We continued working on the same competition and went with the pipelines we initially decided on—random forest and gradient boosting. We submitted an early random forest model and got a log-RMSE of 0.14381 before we were done editing the code. Our second and final random forest submission had a log-RMSE that we were comfortable with (0.13960).

Making our project reproducible was more difficult than we expected. We had trouble getting everything to work together so that someone could run the code using `uv`, supply the data from Kaggle, and automatically generate two submission files: one for random forest and one for gradient boosting.

## Final outcomes

The random forest model initially achieved a Kaggle public leaderboard score of 0.14381. After making adjustments, we improved that score to 0.13960. We then developed a gradient boosting model that incorporated changes to both the modeling approach and feature preprocessing, including engineered variables such as total square footage, total bathrooms, total porch area, and property age. This model achieved a Kaggle score of 0.13263, outperforming both random forest submissions.

![Public Kaggle scores for the two random forest submissions and the gradient boosting submission](figures/kaggle-scores.png)

Overall Quality ranked highest in our random forest feature-importance analysis. It is a rating recorded through the Ames Assessor’s Office property assessment data and measures the overall quality of a home’s construction materials and finishes on a scale of 1 to 10. The boosting model’s top feature was Total Square Footage, followed by Overall Quality, as shown in these figures:

![Gradient boosting feature importance](figures/boosting-importance.png)

![Random forest feature importance](figures/forest-importance.png)

On our local validation set, gradient boosting reduced log-RMSE by 11.6% relative to random forest. On Kaggle’s public leaderboard, it achieved approximately 5.0% lower log-RMSE than the best random forest submission. These results suggest that gradient boosting, combined with the revised preprocessing and feature engineering, provided better predictive performance than our original random forest approach.

The results support the use of gradient boosting for this prediction task based on the evaluations we ran, but there is still room to improve both the model and the method.

![Actual versus predicted sale prices](figures/predicted-prices.png)

## What we learned and would do next

This project taught us that feature engineering and model selection can both have a significant impact on prediction accuracy. We found that gradient boosting performed better than random forest, but we also realized that changing both the model and the features at the same time made it difficult to determine exactly what caused the improvement. If we had more time, we would test both models with and without the engineered features to make a fairer comparison. This would help us better understand whether the improvement came from the algorithm, the additional features, or a combination of both.

## Reproduction, contributions, and sources

The [project README](README.md) explains where to download the data, how to set up the Python environment with `uv`, and how to run the notebook. One notebook run generates both Kaggle submission files and saves a copy with the validation results.

- **Chase Nielsen:** Set up a reproducible Python environment with `uv` in the GitHub repository. Built the baseline model and its Kaggle submission, then developed the gradient-boosting pipeline with engineered features and submitted its predictions. Tested that the documented workflow regenerated both submission files. Wrote results to the README, including the setup and run instructions and the comparison of local validation and Kaggle results.
- **Noah Champagne:** Found the dataset, created the GitHub repository, wrote the code for the random forest pipeline, evaluated it locally, and submitted it to Kaggle. Wrote results for the README and contributed to the checkpoints and final project report.
- **Gunnar Griffith:** Wrote and formatted many of the Markdown reports for the project. Helped debug the project, updated the `.toml` file for new features, and generated visuals for the presentation and final report. Contributed writing and graphics to the feature-importance section and analysis.

We used data and documentation from [Kaggle’s House Prices competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/overview) and used scikit-learn for preprocessing, model fitting, and evaluation. We used ChatGPT to help debug code, revise documentation, prepare rerun instructions, and proofread our report.