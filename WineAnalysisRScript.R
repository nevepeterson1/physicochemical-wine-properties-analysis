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