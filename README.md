# Building energy loads

Can a model predict the heating and cooling requirements of a building shape it has never seen? This project revisits the regression task from Athanasios Tsanas and Angeliki Xifara’s 2012 paper, [Accurate quantitative estimation of energy performance of residential buildings using statistical machine learning tools](https://doi.org/10.1016/j.enbuild.2012.03.003), using a five-nearest-neighbors model.

## Run the experiment

Clone the repository and run `node evaluate.mjs` with Node.js 18 or newer. The dataset is included. No packages or network access are needed.

## Evaluation

Each of the 12 folds holds out one building geometry, defined by the first five design features. All orientation and glazing variants of that geometry stay together. Each simulation receives one held-out prediction. The benchmark predicts the training-set mean separately for each load.

| Model | Heating MAE | Cooling MAE |
| --- | ---: | ---: |
| Training-set mean | 9.937 | 9.344 |
| Five nearest neighbors | 2.986 | 3.150 |

Mean absolute error (MAE) measures the average absolute difference from the simulated load across all 768 held-out predictions. Smaller values are better. Continuous inputs are scaled by their training-fold ranges. Orientation and glazing distribution use a mismatch penalty because their numeric codes represent categories. Each prediction averages neighbors' loads and includes all neighbors tied at the fifth distance.

The results describe generalization across the study's simulated geometries. Performance on metered buildings or other climates requires separate validation.

## Monte Carlo analysis

Run `node evaluate.mjs --monte-carlo` to repeat the paired cluster bootstrap (10,000 draws, seed 2026). Each draw samples 12 shapes with replacement, keeps all variants of each sampled shape together, and measures the baseline MAE minus the model MAE on the same sampled rows. Positive differences favor the model.

| Target | Observed MAE reduction | Central 95% of resampled reductions |
| --- | ---: | ---: |
| Heating | 6.951 | 4.359–8.989 |
| Cooling | 6.194 | 3.549–8.326 |

Predictions stay fixed across draws. The range describes sensitivity to the mix of the 12 observed geometries. It does not quantify training variability or error on real buildings.

## Data

Athanasios Tsanas and Angeliki Xifara, [Energy Efficiency dataset, UCI Machine Learning Repository](https://doi.org/10.24432/C51307), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The included numeric data comes from this [CSV transcription](https://github.com/DS505402428/Energy_Efficiency/blob/main/ENB2012_data.csv), with normalized text encoding and line endings. X1–X8 are relative compactness, surface area, wall area, roof area, overall height, orientation, glazing area and glazing area distribution. Y1 and Y2 are heating and cooling load.
