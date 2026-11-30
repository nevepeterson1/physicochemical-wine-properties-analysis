Wine Analysis Report
================
Neve Peterson
2025-04-23

# Summary

This report explores unique questions in oenology (the study of wines)
using statistical learning techniques and the physicochemical properties
of red and white wines. Four research questions guided the analysis:

- What chemical properties best predict wine quality? Using
  Classification and Regression Trees (CART), alcohol emerged as the
  strongest predictor of wine quality, with higher alcohol levels
  generally associated with higher quality ratings.

- Can we distinguish red and white wines based only on their chemical
  properties? Linear Discriminant Analysis (LDA), Quadratic Discriminant
  Analysis (QDA), and K-Nearest Neighbors (KNN) were applied, with LDA
  achieving perfect classification accuracy. This indicates that
  chemical composition alone is sufficient to distinguish between red
  and white wines.

- Which chemical properties, or relationships between properties, are
  most associated with high quality wines? Principal Component Analysis
  (PCA) was used to reduce dimensionality and identify underlying
  patterns in high quality wines (quality ≥ 6). The analysis revealed
  that higher alcohol, sulfur dioxide, and sulphates tend to be
  associated with higher quality, while higher volatile acidity may be
  linked to lower quality. Additionally, there are multiple chemical
  relationships which manifest as flavor profile balances that are
  important in determining quality, such as: salty vs. sweet, aging
  vs. freshness of taste, dense vs. light-bodied, sweet vs. dry, acidity
  vs. preservation.

- Can we optimize a wine’s properties to create a “perfect” wine? A
  gradient boosted tree model was trained on the data and used to
  simulate wine profiles likely to receive a high quality score. After
  applying realistic chemical bounds, the model suggested that an ideal
  wine would have high alcohol, balanced acidity, low volatile acidity,
  and slightly higher than average residual sugar. This is indicative of
  a slightly sweet white wine.

Overall, this project demonstrates how data-driven methods can be
effectively applied to oenology and offers insights into wine
classification and quality prediction.

# Introduction

The “Wine Quality” dataset was donated to the UC Irvine Machine Learning
Repository by Cortez et al. in 2009. The data is composed of two
separate CSV files, one for red wines and the other for white wines.
Both datasets pertain to Portuguese Vinho Verde wines and are based on
physicochemical tests and sensory analysis. The data can be approached
with either classification or regression problems, though in the
following analysis I will treat the integer output variable
`wine quality` as a continuous variable to allow for exploration of
potential relationships with the physicochemical properties. In addition
to the 11 input variables and one output variable, I will also add a
thirteenth variable, the purpose of which is to preserve wine color
information after binding the data frames together.

Each question of interest is given its own section of the report. Each
section will begin with an introduction to the specific problem at hand
and a justification of the multivariate analysis method(s) chosen to
solve it. Visualizations or numerical results or both will then be shown
and interpreted, leading into a discussion of what was discovered and
how that relates back to the question of interest. At the end of the
report will be a final results section which touches back on the results
of each question and how they tie together.

# Questions of Interest

#### Does alcohol content significantly predict wine quality, and does this relationship differ between red and white wines?

For this question of interest pertaining to the relationship between
alcohol content and wine quality, the most applicable multivariate
analysis method is Classification and Regression Trees (CART). CART is
ideal for modeling nonlinear relationships, which are common in
real-world data such as wine chemistry. Additionally, CART is flexible,
easy to interpret, and is able to uncover relationships and interaction
effects without parametric assumptions. Since the Wine Quality dataset
includes both continuous and categorical variables and I suspect the
effect of alcohol may differ by wine type, CART will allow me to model
these patterns in a robust, data-driven way.

![](STAT456_Final_Report_files/figure-gfm/RQ1-1.png)<!-- -->

Among all features in the data set, alcohol ranked the highest in
variable importance (1002.88, over twice the amount of the second place
variable, density) and also was the first split that CART made. As a
result, we know that alcohol is the strongest standalone predictor of
wine quality in this model. This is something that I had suspected
during my preliminary report.

![](STAT456_Final_Report_files/figure-gfm/RQ1P2-1.png)<!-- -->

Similarly, in the red wine tree, alcohol content less than 11% predicts
a lower quality of 5.3-5.6 while alcohol content equal to or greater
than 11% predicts an improved quality of 5.8-6.4. This same trend is
also seen in the white wine tree, where alcohol content less than 11%
predicts a quality of 5.5-5.8 while alcohol content greater than or
equal to 11% predicts a higher quality of 6.1-6.5. This suggests that
the effect of alcohol content on quality is similar for red and white
wines, with white wines receiving slightly higher quality scores when
they are more alcoholic (alcohol content 12% or greater).

In conclusion, higher alcohol content tends to be associated with higher
wine quality, and while this association varies slightly between red and
white wines, the difference is not significant.

#### Can we predict whether a wine is white or red using only its chemical properties?

For this research question, there are three possible models which may
work: Linear Discriminant Analysis (LDA), Quadratic Discriminant
Analysis (QDA), and K Nearest Neighbors (KNN). As a first step, I built
three models and compared them before deciding which to proceed with.

All three models achieved extremely high classification accuracy, with
LDA performing perfectly (accuracy of 1). This suggests that red and
white wines are highly distinguishable based on their chemical
properties alone. The excellent performance of QDA paired with PCA
(0.9946) and KNN (0.9985) further reinforce the separability of the
classes. I will proceed using LDA as my model; LDA is a strong choice
because it computationally efficient, easy to interpret, and preformed
perfectly on the data.

To better understand how LDA is classifying the wine data, we can
visualize how Linear Discriminant 1 (LD1) separates red and white wines
using a density plot. We can only visualize LD1 because LDA has a
maximum of (k - 1) discriminant axes, where k is how many classes we
have; since we only have two classes, red and white, we only have 1
Linear Discriminant.

![](STAT456_Final_Report_files/figure-gfm/RQ2LDA-1.png)<!-- -->

The density plot above is showing the distribution of red and white
wines along the single LDA axis, LD1. We can see a strong separation
between the distribution which confirms that the wines are highly
distinguishable based on their physicochemical properties.

- Red wines are centered around \\ LD1 \approx -18 \\ and have a wider
  distribution, indicating more variability in the physicochemical
  properties of red wines.

- White wines are centered around \\ LD1 \approx 6 \\ and have a quite
  narrow distribution, suggesting that white wines have more consistent
  chemical profiles.

- The peak density of white wines is nearly three times greater than red
  wines (0.7 vs. 0.25), which reinforces how closely packed together
  white wines are along this discriminant axis.

These findings support the model accuracy results, showing that red and
white wines are not only linearly separable, but also display distinct
patterns in their chemical compositions. Furthermore, the tighter
clustering of white wines suggests that classification models may have
an easier time identifying white wines compared to red ones.

#### Which chemical properties, or relationships between chemical properties, are most strongly associated with high quality wines?

To answer this research question, I have chosen Principal Component
Analysis (PCA) as the best multivariate method. PCA is a dimensional
reduction algorithm, and so it helps to reduce complex, multivariate
data sets into a smaller number of interpretable patterns. However, PCA
is not able to answer which chemical properties have the greatest impact
on quality because it is only looking for overall variance in the data.
To fix this, we can filter the wine data set to only include wines with
a quality of 6 or above; after doing this, PCA will show us which
chemical properties are most characteristic of higher quality wines.

In order to keep approximately 80% of the total variance in the data,
which is the standard for exploratory data analysis, we need to retain 5
principal components (79.6%). To visualize these principal components,
we can make a bar plot faceted by principal component. Each bar plot
represents a principal component and shows the importance of each
variable on the component. A larger bar to the left (red or orange)
represents a larger negative impact, while a larger bar to the right
(purple) represents a larger positive impact.

![](STAT456_Final_Report_files/figure-gfm/RQ3Vis-1.png)<!-- -->

- PC1: The positive loadings for `free sulfur dioxide` and
  `total sulfur dioxide` suggest that wines with higher concentrations
  of sulfur dioxide may score higher on this component. Since sulfur
  dioxide is commonly used as a preservative, higher levels may indicate
  wines that are more stable or aged. This component may reflect the
  known real-world relationship between aging and perceived wine
  quality, as aged wines are often rated higher.

- PC2: This component is dominated by a large positive loading for
  `alcohol`, which indicates that this component could be pointing
  towards a relationship we have already confirmed previously: wines
  with higher alcohol content tend to have higher perceived quality.
  Meanwhile, `residual sugar` and `density` both have large negative
  loadings. Density of wine is controlled primarily by alcohol content
  and sugar content; coupled with the loading values, this principal
  component may be capturing the relationship between residual sugar,
  alcohol, and density that manifests as light-bodied vs. dense wines.

- PC3: The strong positive loading for `fixed acidity` and strong
  negative loading for `pH` reinforce a known chemical relationship;
  lower pH corresponds with higher acidity. Additionally, the negative
  loading for `volatile acidity` is meaningful as wines with a lower
  volatile acidity are typically of higher perceived quality; this is
  because volatile acidity is known to cause wine to spoil or develop a
  vinegar-like taste. As such, this component may be capturing the
  relationship between acidity and preservation.

- PC4: The negative loading for `sulphates`, a class of preservatives,
  combined with the negative loadings for `pH` and sulfur dioxide
  variables, may reflect a relationship between acidity and
  preservation. This component could be reflecting the real-world
  relationship in which wines tend to lose acidity as they age.

- PC5: The positive loadings for `alcohol`, `residual sugar`, and
  `sulphates` suggest that this component captures wines that are both
  stronger and sweeter. However, the strong negative loading for
  `chlorides` points towards a saltier subset of wines being captured by
  this component. As a result, this component seems to capture the
  relationship between salty and sweet.

Overall, PCA has shown that some chemical characteristics appear to
correlate with wine quality. Positive associations with quality include:
higher alcohol, sulfur dioxide, and sulphates. Negative associations
with quality include: higher volatile acidity and perhaps residual
sugar, depending on the context. However, PCA is best at capturing
relationships, not individual effects. Some of the relationships which
may contribute to a wines quality are: salty vs. sweet, preservatives
and aging vs. freshness of taste, dense and sweet vs. light-bodied and
dry, acidity vs. preservation.

#### Is it possible to optimize physicochemical properties to create the “perfect” wine? That is, could one possibly optimize a fictional wines properties such that it receives a quality score of 10 from a model trained off of the Wine Quality data set?

This problem aims to reverse-engineer the concept of a perfect wine.
Specifically, the goal is to determine whether it is theoretically
possible, based on the data, to identify a set of physicochemical
properties that would yield a wine rated 10/10 in quality. Since no
wines in the dataset have a quality rating of 10, this is an
extrapolation problem; we will be building a model to “imagine” what
properties such a wine would have based only on its understanding of
wines rated from 3 to 9.

The steps for this problem are as follows:

1.  Train a model using the data on physicochemical properties that can
    accurately predict wine quality.

2.  Use the trained model to optimize input features such that the
    predicted quality is maximized.

3.  Interpret the results: based on the physicochemial profile procured,
    what would this wine be like? Taste, color, perhaps even smell?

In my first attempt to solve this problem, I created two models: a
random forest and a gradient boosted tree. However, I did not set any
constraints for the variables; that is, I allowed the models to generate
any values for each variable, ignoring real-world constraints (such as
allowing the alcohol content to become negative, which is impossible).
Thus, this attempt failed; the better model (gradient boosting) produced
unreasonable scores that could not be implemented in real life. This is
an example of how extrapolating data (extending your data beyond what
you actually have) can go wrong if limitations are not taken into
careful consideration. While this model was able to achieve a score of
10, it was only able to do so by expanding into the theoretical realm.

My next attempt aimed for a more reality-grounded approach. I
implemented constraints on variable values to be within reasonable
bounds; these bounds were determined by calculating the range for each
variable in the observed data set, and using those ranges as the bounds
for model prediction. This method also has its own limitations: what if
the “perfect wine” has 15% alcohol, but the maximum in the data set is
less than that? After setting these bounds, I then sampled from the
resulting possible distribution(s) to create a sampling distribution of
fictitious wines. This is the data that the model then uses to predict
quality. From here, the code then selects the fictional wine with the
highest predicted score (as close to 10 as we can get) and calls it our
“perfect wine”.

To further improve results, I again created two models—a random forest
and a gradient boosted tree—and coded so that the model with the lowest
error would be selected for further analysis; the model chosen was the
gradient boosted tree.

The highest quality wine produced by this process has the following
characteristics:

- `fixed acidity` : 5.21 g/L
  - Mildly acidic and within the typical range. (Puckette, n.d.)
- `volatile acidity` : 0.20 g/L
  - Low; this is good as high volatile acidity is associated with
    spoilage. (Puckette, n.d.)
- `citric acid` : 1.15 g/L
  - High; most wines have between 0.2 g/L and 1 g/L of citric acid.
    Citric acid contributes a fresh flavor that can balance the overall
    flavor profile; it then follows that this wine may have a fresh and
    balance flavor. (Laffort, n.d.)
- `residual sugar` : 14.44 g/L
  - Somewhat sweet; perhaps an off-dry wine or a medium-sweet.
- `chlorides` : 0.25 g/L
  - Average; chlorides contribute to the saltiness of wine.
- `total sulfur dioxide` : 55.4 mg/L
  - On the low side for aged wines, which typically have at least 50
    mg/L of sulfur dioxide. This wine may be aged. (International
    Organisation of Vine and Wine \[OIV\], 2021)
- `density` : 0.987 g/mL
  - This wine has average density; the typical density for wine is 0.99
    g/mL. (Budziak-Wieczorek et al., 2023)
- `pH` : 3.44
  - This is typical of both red and white wines; this pH doesn’t tell us
    much on its own. (Puckette, n.d.)
- `sulphates` : 1.94 g/L
  - Quite high; this is typical of sweet white wines. Any other kind of
    wine would have lower levels of sulphates.
- `alcohol` : 13.48%
  - Quite high (for our data); as we know, a higher alcohol content is
    linked with a higher percieved quality.
- total acidity : 6.56 g/L
  - Coupled with the pH of 3.44, this wine likely has an acidic flavor
    profile. This may seem obvious, but total acidity and pH have a
    complicated relationship, making their interpretation difficult.
    (Puckette, n.d.)

The wine with these characteristics most likely leans towards a slightly
sweet, vibrant, and fresh flavor profile that is well rounded. Its
acidity would be well-balanced and it would have a low risk of spoilage.
It follows that the “perfect wine” is a high alcohol medium-sweet white
wine. This is not typical of Portuguese Vinho Verde wines; as such, this
wine would stand out among its companions.

This wine was given a quality rating of 6.77 by the model. This is quite
lower than I had hoped for, however, such a result has actually provided
more information than achieving a score of 10 would have. Here is why:

Our analysis for this question was based only on chemical properties. No
data on physical traits such as aroma, flavor balance, years aged, or
terroir (the combination of environmental factors which influence the
taste of grapes and wine made from them) was provided. The model did its
best to optimize quality, however, “failure” to do so provides valuable
insight. The physical characteristics of wine, such as aroma, and other
factors the model was unable to consider in the analysis, such as aging
or terroir, may be some of the most important factors affecting
perceived quality. The difficulty with these traits is that they are
more subjective than chemical traits; some people have developed a taste
for aged wines or wines from a specific region, while others may be more
focused on characteristics controlled primarily by the chemical profile
such as sweetness or acidity. It follows that one can, according to this
analysis, optimize the chemical traits of wines to maximize perceived
quality; however, this alone is not enough to develop the “perfect
wine”. In conclusion, for winemakers trying to create their own “perfect
wine” there is a chemical blueprint which they can follow to maximize
perceived quality; however, they should give special consideration to
non-chemical traits, as this may be where the real magic happens.

# Results

This report used statistical learning to explore how wine chemistry
relates to quality. Using the CART method, I found that alcohol content
is the most powerful predictor of wine quality overall, however, there
is no significant difference between red and white wines when using only
alcohol content to predict quality. Furthermore, using LDA, I found that
chemical composition alone is sufficient to perfectly distinguish red
from white wines. Considered together, these findings suggest that while
red and white wines have distinct chemical profiles, one cannot
accurately predict a wine’s quality based off of only its color.

Principal Component Analysis revealed that high-quality wines tend to
have higher alcohol, lower volatile acidity, and balanced acidity
profiles, suggesting that certain measurable traits consistently align
with better perceived quality. Furthermore, PCA revealed that there are
certain flavor profile balances which are important in creating a high
quality wine, such as salty vs. sweet, aging vs. freshness of taste,
dense vs. light-bodied, and acidity vs. preservation.

Finally, by simulating a “perfect wine” using predictive models, I
identified a plausible chemical profile associated with the highest
quality: moderate acidity, low spoilage markers, elevated alcohol, and a
hint of sweetness. This suggests that while taste is subjective,
high-quality wines often share a common chemical blueprint. Furthermore,
the “perfect wine” discovered has traits that are not common in
Portuguese Vinho Verde wines. This suggests that perhaps the best wines
are also the most unique; winemakers should not be afraid to branch out
and try new things!

# References

Puckette, M. (n.d.). Understanding acidity in wine. Wine Folly.
Retrieved April 24, 2025, from
<https://winefolly.com/deep-dive/understanding-acidity-in-wine/>

Laffort. (n.d.). Citric acid and diacetyl. Retrieved April 24, 2025,
from
<https://laffort.com/wp-content/uploads/Laffort_USA/Website%20Additions/Handbook%20Pages/Articles/Citric_Acid_And_Diacetyl.pdf>

International Organisation of Vine and Wine (OIV). 2021. SO₂ and wine: A
review. Retrieved April 24, 2025, from
<https://www.oiv.int/public/medias/7840/oiv-collective-expertise-document-so2-and-wine-a-review.pdf>

Budziak-Wieczorek, I., Mašán, V., Rząd, K., Gładyszewska, B., Karcz, D.,
Burg, P., & Čížková, A. (2023). Evaluation of the quality of selected
white and red wines produced from Moravia region of Czech Republic using
physicochemical analysis, FTIR infrared spectroscopy and chemometric
techniques. Molecules, 28(17), 6326.
<https://doi.org/10.3390/molecules28176326>

Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009).
Modeling wine preferences by data mining from physicochemical
properties. Decision Support Systems, 47(4), 547-553.

# Appendix

``` r
## installing packages
library(rpart)
library(rpart.plot)
library(tidyverse)
library(MASS) 
library(class)
library(caret)
library(randomForest)
library(gbm)

## loading in the data, binding into one dataframe 
wine_red = read.csv("data/winequality-red.csv", sep = ";") %>%
  mutate(color = "red")
wine_white = read.csv("data/winequality-white.csv", sep = ";") %>%
  mutate(color = "white")
wine = bind_rows(wine_red, wine_white)

## Research Question 1

## create interaction term for alcohol and color
wine$alcohol_color_interaction = with(wine, ifelse(color == "red", alcohol * 1, alcohol * 0))

## tree of all variables
tree_full = rpart(quality ~ . - alcohol_color_interaction,
                   data = wine,
                   method = "anova")

rpart.plot(tree_full, type = 3, fallen.leaves = TRUE, box.palette = "Blues",
           main = "Regression Tree for Wine Quality (All Variables)")
##tree_full$variable.importance

## fit regression tree model (alcohol, color, interaction)
tree_model = rpart(quality ~ alcohol + color + alcohol_color_interaction,
                    data = wine,
                    method = "anova")

## plot tree
rpart.plot(tree_model,
           type = 3,
           fallen.leaves = TRUE,
           box.palette = "Blues",
           main = "Regression Tree for Wine Quality (Alcohol, Color, and Interaction")
##tree_model$variable.importance

set.seed(123)
train_index = sample(nrow(wine), 0.8 * nrow(wine))
train = wine[train_index, ]
test = wine[-train_index, ]

## fit on training data
tree_model_train = rpart(quality ~ alcohol + color + alcohol_color_interaction,
                          data = train,
                          method = "anova")

## predict on test data
predictions = predict(tree_model_train, newdata = test)

## evaluate
mse = mean((predictions - test$quality)^2)
r_squared = 1 - (sum((predictions - test$quality)^2) / sum((mean(train$quality) - test$quality)^2))


## red wine tree
tree_red = rpart(quality ~ alcohol,
                  data = wine_red,
                  method = "anova")

## white wine tree
tree_white = rpart(quality ~ alcohol,
                    data = wine_white,
                    method = "anova")

par(mfrow = c(1, 2))

rpart.plot(tree_red,
           type = 3,
           fallen.leaves = TRUE,
           box.palette = "Reds",
           main = "Red Wine Tree (Alcohol)")

rpart.plot(tree_white,
           type = 3,
           fallen.leaves = TRUE,
           box.palette = "Greens",
           main = "White Wine Tree (Alcohol)")

par(mfrow = c(1, 1))

## predict and calculate R2 for red
pred_red = predict(tree_red, newdata = wine_red)
r2_red = 1 - sum((pred_red - wine_red$quality)^2) / sum((mean(wine_red$quality) - wine_red$quality)^2)

## predict and calculate R2 for white
pred_white = predict(tree_white, newdata = wine_white)
r2_white = 1 - sum((pred_white - wine_white$quality)^2) / sum((mean(wine_white$quality) - wine_white$quality)^2)

## End RQ 1

## Research Question 2

## data processing for Q2
set.seed(123)

features = wine %>% dplyr::select(-quality, -color)
target = factor(wine$color, levels = c("red", "white"))

## train/test 80/20
train_index = createDataPartition(target, p = 0.8, list = FALSE)
X_train = features[train_index, ]
X_test = features[-train_index, ]
y_train = target[train_index]
y_test = target[-train_index]

## LDA
lda_model = lda(x = X_train, grouping = y_train)
lda_pred = predict(lda_model, newdata = X_test)$class
lda_pred = factor(lda_pred, levels = c("red", "white"))
lda_conf = confusionMatrix(lda_pred, y_test)

## PCA
pca_model = prcomp(X_train, center = TRUE, scale. = TRUE)
X_train_pca = pca_model$x[, 1:5]
X_test_pca = predict(pca_model, newdata = X_test)[, 1:5]

## QDA
qda_model = qda(x = X_train_pca, grouping = y_train)
qda_pred = predict(qda_model, newdata = X_test_pca)$class
qda_pred = factor(qda_pred, levels = c("red", "white"))
qda_conf = confusionMatrix(qda_pred, y_test)

## KNN (k=5)
X_train_scaled = scale(X_train)
X_test_scaled = scale(X_test, 
                       center = attr(X_train_scaled, "scaled:center"), 
                       scale = attr(X_train_scaled, "scaled:scale"))

knn_pred = knn(train = X_train_scaled, test = X_test_scaled, cl = y_train, k = 5)
knn_pred = factor(knn_pred, levels = c("red", "white"))
knn_conf = confusionMatrix(knn_pred, y_test)

## compare

##data.frame(
##  Model = c("LDA", "QDA (PCA)", "KNN (k=5)"),
##  Accuracy = c(
##    lda_conf$overall['Accuracy'],
##    qda_conf$overall['Accuracy'],
##    knn_conf_5$overall['Accuracy']
##  )
##)

## refit LDA on full data
lda_full = lda(color ~ ., data = wine %>% dplyr::select(-quality))
lda_pred = predict(lda_full)

lda_df = data.frame(LD1 = lda_pred$x[, 1], Color = wine$color)

## density plot
ggplot(lda_df, aes(x = LD1, fill = Color)) +
  geom_density(alpha = 0.6) +
  labs(title = "Distribution of Wines Along LDA Axis",
       x = "Linear Discriminant 1 (LD1)",
       y = "Density",
       fill = "Wine Color") +
  theme_minimal()

## End RQ2

## Research Question 3

## PCA, filtered to quality >= 6
wine_features = wine %>% filter(quality >= 6) %>% dplyr::select(-quality, -color)
pca_model = prcomp(wine_features, center = TRUE, scale. = TRUE)

loadings_df = as.data.frame(pca_model$rotation[, 1:5])
loadings_df$Variable = rownames(loadings_df)

## tidying up (pivoting longer)
loadings_long = loadings_df %>%
  pivot_longer(cols = starts_with("PC"),
               names_to = "Principal_Component",
               values_to = "Loading")

## plotting
ggplot(loadings_long, aes(x = reorder(Variable, abs(Loading)), y = Loading, fill = Loading)) +
  geom_col(show.legend = FALSE) +
  facet_wrap(~ Principal_Component, scales = "free_y") +
  coord_flip() +
  labs(title = "Variable Loadings for First 5 Principal Components",
       x = "Variable",
       y = "Loading") +
  scale_fill_gradient2(low = "red", mid = "white", high = "blue", midpoint = 0) +
  theme_minimal()

## End RQ3

## Research Question 4
## This code is the beginning of RQ4 and is split halfway through - one ending represents
## my first failed attempt (without bounds) and the second ending represents the
## attempt where bounds were implemented 

## data prep
wine_model = wine %>% dplyr::select(-color) 

set.seed(123)
split = createDataPartition(wine_model$quality, p = 0.8, list = F)
train = wine_model[split, ]
test = wine_model[-split, ]

## random forest model
rf_model = randomForest(quality ~ ., data = train, ntree = 500, importance = T)
rf_pred = predict(rf_model, newdata = test)
rf_rmse = sqrt(mean((rf_pred - test$quality)^2))
rf_r2 = 1 - sum((rf_pred - test$quality)^2) / sum((mean(train$quality) - test$quality)^2)

## gradient boosting model
gbm_model = gbm(quality ~ ., data = train, distribution = "gaussian", n.trees = 5000,
                 interaction.depth = 4, shrinkage = 0.01, cv.folds = 5, verbose = FALSE)
best_iter = gbm.perf(gbm_model, method = "cv")
gbm_pred = predict(gbm_model, newdata = test, n.trees = best_iter)
gbm_rmse = sqrt(mean((gbm_pred - test$quality)^2))
gbm_r2 = 1 - sum((gbm_pred - test$quality)^2) / sum((mean(train$quality) - test$quality)^2)

## choose best model and find ideal wine
best_model = if (gbm_r2 > rf_r2) gbm_model else rf_model

## NO BOUNDS VERSION ENDING 

## simulate optimization
set.seed(123)
grid = as.data.frame(matrix(runif(10000, min = 0, max = 1), ncol = ncol(train) - 1))
colnames(grid) = names(train)[names(train) != "quality"]

## scale grid
scaled_grid = sweep(grid, 2, apply(train[, -ncol(train)], 2, mean), "-")
scaled_grid = sweep(scaled_grid, 2, apply(train[, -ncol(train)], 2, sd), "/")
scaled_grid = as.data.frame(scaled_grid)

## unscale to original feature space
ideal_pred = if (inherits(best_model, "gbm")) {
  predict(best_model, newdata = scaled_grid, n.trees = best_iter)
} else {
  predict(best_model, newdata = scaled_grid)
}

## extract the row closest to 10
ideal_row = scaled_grid[which.min(abs(ideal_pred - 10)), ]
ideal_row

### BOUNDED VERSION ENDING
ranges = apply(train[, -which(names(train) == "quality")], 2, range)

set.seed(123)
n_synthetic = 5000
synthetic_wines = data.frame(matrix(nrow = n_synthetic, ncol = ncol(ranges)))
colnames(synthetic_wines) = colnames(ranges)

for (i in seq_along(ranges)) {
  synthetic_wines[[i]] = runif(n_synthetic, min = ranges[1, i], max = ranges[2, i])
}

preds_realistic = if (inherits(best_model, "gbm")) {
  predict(best_model, newdata = synthetic_wines, n.trees = best_iter)
} else {
  predict(best_model, newdata = synthetic_wines)
}

ideal_realistic_row = synthetic_wines[which.min(abs(preds_realistic - 10)), ]
ideal_realistic_score = preds_realistic[which.min(abs(preds_realistic - 10))]

##ideal_realistic_row
##ideal_realistic_score
```
