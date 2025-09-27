## R Code for Feature Selection: 

# libraries
library(glmnet)      
library(randomForest) 
library(e1071)        
library(ggplot2)      
library(rpart)      
library(caret)     

# Loading the dataset 
wdbc.data <- read.table(file = "/Users/nehaanand/Downloads/wdbc.data", sep = ",", header = FALSE)

# column names
colnames(wdbc.data) <- c("ID", "Diagnosis", 
                         "Mean_Radius", "Mean_Texture", "Mean_Perimeter", "Mean_Area", "Mean_Smoothness", "Mean_Compactness", "Mean_Concavity", "Mean_Concave_points", "Mean_Symmetry", "Mean_Fractal_dimension",
                         "SD_Radius", "SD_Texture", "SD_Perimeter", "SD_Area", "SD_Smoothness", "SD_Compactness", "SD_Concavity", "SD_Concave_points", "SD_Symmetry", "SD_Fractal_dimension",
                         "Largest_Radius", "Largest_Texture", "Largest_Perimeter", "Largest_Area", "Largest_Smoothness", "Largest_Compactness", "Largest_Concavity", "Largest_Concave_points", "Largest_Symmetry", "Largest_Fractal_dimension")

# Convert diagnosis to B: benign = 0, M: malignant = 1
wdbc.data$Diagnosis <- factor(wdbc.data$Diagnosis, levels = c("B", "M"))

# Remove ID column 
wdbc.data <- wdbc.data[, -1] # rm 1st column

# Standardize features (excluding Diagnosis column)
wdbc_scaled <- wdbc.data
wdbc_scaled[, -1] <- scale(wdbc_scaled[, -1]) # scaling the data


# split data into training and testing sets
set.seed(202411)
trainIndex <- sample(1:nrow(wdbc_scaled), 0.7 * nrow(wdbc_scaled)) # 70% for training
trainData <- wdbc_scaled[trainIndex, ]
testData <- wdbc_scaled[-trainIndex, ]

# LASSO Regression
# Normalize predictors for LASSO
x_train <- as.matrix(trainData[, -1]) # Predictors
y_train <- ifelse(trainData$Diagnosis == "M", 1, 0) # Response (binary numeric for glmnet)
set.seed(202411)
lasso.cv <- cv.glmnet(x_train, y_train, alpha = 1, family = "binomial")
best_lambda <- lasso.cv$lambda.min
lasso_model <- glmnet(x_train, y_train, alpha = 1, lambda = best_lambda, family = "binomial")

# significant features from LASSO
lasso_features <- coef(lasso_model, s = best_lambda)
lasso_features <- as.data.frame(as.matrix(lasso_features))
lasso_features <- lasso_features[lasso_features != 0, , drop = FALSE]
lasso_features <- data.frame(Feature = rownames(lasso_features), Coefficient = lasso_features[,1])

# Plot LASSO 
ggplot(lasso_features[-1, ], aes(x = reorder(Feature, Coefficient), y = Coefficient)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() +
  labs(title = "LASSO Feature Importance", x = "Features", y = "Coefficient Value") +
  theme_minimal()

# Random Forest
set.seed(202411)
rf_model <- randomForest(Diagnosis ~ ., data = trainData, importance = TRUE, ntree = 500)
rf_importance <- importance(rf_model)
rf_importance_df <- data.frame(Feature = rownames(rf_importance), Importance = rf_importance[,1])

# Plot Random Forest 
ggplot(rf_importance_df[order(-rf_importance_df$Importance),][1:10,], aes(x = reorder(Feature, Importance), y = Importance)) +
  geom_bar(stat = "identity", fill = "skyblue") +
  coord_flip() +
  labs(title = "Random Forest Feature Importance (Top 10)", x = "Features", y = "Importance") +
  theme_minimal()


#decision tree

# decision tree with cross-validation
set.seed(202411)
tree_model <- train(
  Diagnosis ~ ., 
  data = trainData, 
  method = "rpart", 
  trControl = trainControl(method = "cv", number = 10, savePredictions = TRUE),
  tuneLength = 10  # Automatically search for the best complexity parameter (cp)
)

print(tree_model)

# testing model on the test set
tree_pred <- predict(tree_model, newdata = testData)

# Confusion matrix
tree_cm <- table(Predicted = tree_pred, Actual = testData$Diagnosis)
print(tree_cm)

# feature importance
tree_importance <- varImp(tree_model, scale = TRUE)
tree_importance_df <- data.frame(
  Feature = rownames(tree_importance$importance),
  Importance = tree_importance$importance[, 1]
)
tree_importance_df <- tree_importance_df[order(-tree_importance_df$Importance), ]

# Plot decision tree
ggplot(tree_importance_df[1:10, ], aes(x = reorder(Feature, Importance), y = Importance)) +
  geom_bar(stat = "identity", fill = "skyblue") +
  coord_flip() +
  labs(
    title = "Decision Tree Feature Importance (Top 10)",
    x = "Features",
    y = "Importance"
  ) +
  theme_minimal()




# (i): LASSO Regression
set.seed(202411)
lasso_model <- train(
  Diagnosis ~ ., 
  data = trainData, 
  method = "glmnet",  # LASSO regression
  trControl = trainControl(method = "cv", number = 10),
  tuneGrid = expand.grid(alpha = 1, lambda = seq(0.001, 0.1, by = 0.005)),  # alpha = 1 for LASSO
  family = "binomial"  # Binary classification
)

# Print model summary
print(lasso_model)

# Evaluate
lasso_pred <- predict(lasso_model, newdata = testData) # Predictions on test dataset
# Confusion matrix
lasso_cm <- table(Predicted = lasso_pred, Actual = testData$Diagnosis)
lasso_cm
# (ii): Random Forest
set.seed(202411)
rf_model <- train(
  Diagnosis ~ ., 
  data = trainData, 
  method = "rf",  # Random Forest
  trControl = trainControl(method = "cv", number = 10), 
  ntree = 500  # Number of trees
)
# Print model summary
print(rf_model)

# Evaluate
rf_pred <- predict(rf_model, newdata = testData) # Predictions on test dataset

# Confusion matrix
rf_cm <- table(Predicted = rf_pred, Actual = testData$Diagnosis)
rf_cm

# (1): Calculate Performance Metrics for Each Model

# LASSO Metrics
lasso_TP <- lasso_cm["M", "M"]
lasso_TN <- lasso_cm["B", "B"]
lasso_FP <- lasso_cm["B", "M"] 
lasso_FN <- lasso_cm["M", "B"]
lasso_accuracy <- (lasso_TP + lasso_TN) / sum(lasso_cm)
lasso_precision <- lasso_TP / (lasso_TP + lasso_FP)
lasso_recall <- lasso_TP / (lasso_TP + lasso_FN)
lasso_f1_score <- 2 * (lasso_precision * lasso_recall) / (lasso_precision + lasso_recall)

# Random Forest Metrics
rf_TP <- rf_cm["M", "M"]
rf_TN <- rf_cm["B", "B"]
rf_FP <- rf_cm["B", "M"] 
rf_FN <- rf_cm["M", "B"]
rf_accuracy <- (rf_TP + rf_TN) / sum(rf_cm)
rf_precision <- rf_TP / (rf_TP + rf_FP)
rf_recall <- rf_TP / (rf_TP + rf_FN)
rf_f1_score <- 2 * (rf_precision * rf_recall) / (rf_precision + rf_recall)

# Decision Tree Metrics
tree_TP <- tree_cm["M", "M"]
tree_TN <- tree_cm["B", "B"]
tree_FP <- tree_cm["B", "M"] 
tree_FN <- tree_cm["M", "B"]
tree_accuracy <- (tree_TP + tree_TN) / sum(tree_cm)
tree_precision <- tree_TP / (tree_TP + tree_FP)
tree_recall <- tree_TP / (tree_TP + tree_FN)
tree_f1_score <- 2 * (tree_precision * tree_recall) / (tree_precision + tree_recall)

# Print Metrics
cat("Decision Tree Metrics:\n")
cat("Accuracy: ", tree_accuracy, "\n")
cat("Precision: ", tree_precision, "\n")
cat("Recall: ", tree_recall, "\n")
cat("F1 Score: ", tree_f1_score, "\n")


# Combine Results 
results <- data.frame(
  Model = c("LASSO Regression", "Random Forest", "Decision Tree"),
  Accuracy = c(lasso_accuracy, rf_accuracy, tree_accuracy),
  Precision = c(lasso_precision, rf_precision, tree_precision),
  Recall = c(lasso_recall, rf_recall, tree_recall),
  F1_Score = c(lasso_f1_score, rf_f1_score, tree_f1_score)
)

print("Model Performance Metrics:")
print(results)

# Convert Results to Long Format
models <- rep(results$Model, each = 4)  # Repeat each model name for all metrics
metrics <- rep(c("Accuracy", "Precision", "Recall", "F1_Score"), times = nrow(results))  # Repeat metric names
scores <- c(results$Accuracy, results$Precision, results$Recall, results$F1_Score)  # Combine scores

results_long <- data.frame(Model = models, Metric = metrics, Score = scores)

# (4): overall plot
ggplot(results_long, aes(x = Model, y = Score, fill = Metric)) +
  geom_bar(stat = "identity", position = "dodge") +
  labs(title = "Comparison of Model Performance Metrics",
       x = "Model",
       y = "Score") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 0, hjust = 1),
        axis.title.x = element_text(face = "bold"),
        axis.title.y = element_text(face = "bold"),
        plot.title = element_text(hjust = 0.5, face = "bold", size = 14),  # centered title
        legend.position = "top",
        legend.title = element_text(face = "bold")) +
  scale_fill_brewer(palette = "Set2")

##################################################################################################
## R Code for Classification Accuracy

## Libraries
library(caret) # logistic regression with cross-validation
library(randomForest) 
library(adabag) # boosting 
library(rpart)
library(e1071) # support vector machines (SVMs)
library(ggplot2)

## Process data 
# Load the dataset
wdbc.data <- read.table(file = "wdbc.data", sep = ",", header = FALSE)

# Assign column names
colnames(wdbc.data) <- c("ID", "Diagnosis", 
                         "Mean_Radius", "Mean_Texture", "Mean_Perimeter", "Mean_Area", "Mean_Smoothness", "Mean_Compactness", "Mean_Concavity", "Mean_Concave_points", "Mean_Symmetry", "Mean_Fractal_dimension",
                         "SD_Radius", "SD_Texture", "SD_Perimeter", "SD_Area", "SD_Smoothness", "SD_Compactness", "SD_Concavity", "SD_Concave_points", "SD_Symmetry", "SD_Fractal_dimension",
                         "Largest_Radius", "Largest_Texture", "Largest_Perimeter", "Largest_Area", "Largest_Smoothness", "Largest_Compactness", "Largest_Concavity", "Largest_Concave_points", "Largest_Symmetry", "Largest_Fractal_dimension")

# Convert Diagnosis to a binary factor (B: benign = 0, M: malignant = 1)
wdbc.data$Diagnosis <- factor(wdbc.data$Diagnosis, levels = c("B", "M"))

# Remove ID
wdbc.data <- wdbc.data[, -1] # rm 1st column

# Standardize features (excluding Diagnosis column)
wdbc_scaled <- wdbc.data
wdbc_scaled[, -1] <- scale(wdbc_scaled[, -1]) # scaling the data

# Split the data into training and testing sets
set.seed(202411)
trainIndex <- sample(1:nrow(wdbc_scaled), 0.7 * nrow(wdbc_scaled)) # 70% for training
trainData <- wdbc_scaled[trainIndex, ]
testData <- wdbc_scaled[-trainIndex, ]

## Implement & Evaluate Models
# (i): Logistic Regression
# Logistic Regression with Lasso 
set.seed(202411)
lasso_model <- train(
  Diagnosis ~ ., 
  data = trainData, 
  method = "glmnet",  # Lasso regression
  trControl = trainControl(method = "cv", number = 10), 
  tuneGrid = expand.grid(alpha = 1, lambda = seq(0.001, 0.1, by = 0.005)),  # alpha = 1 for lasso
  family = "binomial"  # Binary classification
)

# Print model summary
print(lasso_model)

# Evaluate
lasso_pred <- predict(lasso_model, newdata = testData)
lasso_cm <- table(Predicted = lasso_pred, Actual = testData$Diagnosis)
lasso_cm

# (ii): Decision Tree
# Decision Tree with cross-validation
set.seed(202411)
tree_model <- train(Diagnosis ~ ., data = trainData, method = "rpart",
                    trControl = trainControl(method = "cv", number = 10, savePredictions = TRUE))

# Print model summary
print(tree_model)

# Evaluate
tree_pred <- predict(tree_model, newdata = testData)

# Confusion matrix
tree_cm <- table(Predicted = tree_pred, Actual = testData$Diagnosis)
tree_cm

# (iii): Random Forest
# Random Forest with cross-validation
set.seed(202411)
rf_model <- train(Diagnosis ~ ., data = trainData, method = "rf", ntree = 500,
                  trControl = trainControl(method = "cv", number = 10, savePredictions = TRUE))

# Print model summary
print(rf_model)

# Evaluate
rf_pred <- predict(rf_model, newdata = testData)

# Confusion matrix
rf_cm <- table(Predicted = rf_pred, Actual = testData$Diagnosis)
rf_cm


# (iv): Boosting (may be more accurate than a single decision tree)
# Boosting with cross-validation
set.seed(202411)
boost_model <- boosting(Diagnosis ~ ., data = trainData, boos = TRUE, mfinal = 50)

# Predict on the training data for cross-validation-like evaluation
boost_cv <- boosting.cv(Diagnosis ~ ., data = trainData, v = 10, boos = TRUE, mfinal = 50)

# Print cross-validation results
print(boost_cv)

boost_cm <- boost_cv$confusion
boost_cm


# (v): SVM
set.seed(202411)
svm_model <- train(Diagnosis ~ ., data = trainData, 
                   method = "svmLinear", # Linear SVM
                   trControl = trainControl(method = "cv", number = 10),
                   tuneGrid = expand.grid(C = seq(0.1, 2, by = 0.1)) # Tuning the regularization parameter C
)
print(svm_model)

# Evaluate
svm_pred <- predict(svm_model, newdata = testData) # Predictions on test dataset
# Confusion matrix
svm_cm <- table(Predicted = svm_pred, Actual = testData$Diagnosis)
svm_cm

## Compare Models
# Logistic Regression - Lasso
# Extract values 
lasso_TP <- lasso_cm["M", "M"]  # True Positives
lasso_TN <- lasso_cm["B", "B"]  # True Negatives
lasso_FP <- lasso_cm["B", "M"]  # False Positives
lasso_FN <- lasso_cm["M", "B"]  # False Negatives
lasso_accuracy <- (lasso_TP + lasso_TN) / sum(lasso_cm)  # Accuracy
lasso_precision <- lasso_TP / (lasso_TP + lasso_FP)      # Precision
lasso_recall <- lasso_TP / (lasso_TP + lasso_FN)         # Recall
lasso_f1_score <- 2 * (lasso_precision * lasso_recall) / (lasso_precision + lasso_recall)  # F1 Score

# Decision Tree
# Extract values for Decision Tree
tree_TP <- tree_cm["M", "M"]
tree_TN <- tree_cm["B", "B"]
tree_FP <- tree_cm["B", "M"]
tree_FN <- tree_cm["M", "B"]
tree_accuracy <- (tree_TP + tree_TN) / sum(tree_cm)
tree_precision <- tree_TP / (tree_TP + tree_FP)
tree_recall <- tree_TP / (tree_TP + tree_FN)
tree_f1_score <- 2 * (tree_precision * tree_recall) / (tree_precision + tree_recall)

# Random Forest
# Extract values for Random Forest
rf_TP <- rf_cm["M", "M"]
rf_TN <- rf_cm["B", "B"]
rf_FP <- rf_cm["B", "M"]
rf_FN <- rf_cm["M", "B"]
rf_accuracy <- (rf_TP + rf_TN) / sum(rf_cm)
rf_precision <- rf_TP / (rf_TP + rf_FP)
rf_recall <- rf_TP / (rf_TP + rf_FN)
rf_f1_score <- 2 * (rf_precision * rf_recall) / (rf_precision + rf_recall)

# Boosting
# Extract values for Boosting
boost_TP <- boost_cm["M", "M"]
boost_TN <- boost_cm["B", "B"]
boost_FP <- boost_cm["B", "M"]
boost_FN <- boost_cm["M", "B"]
boost_accuracy <- (boost_TP + boost_TN) / sum(boost_cm)
boost_precision <- boost_TP / (boost_TP + boost_FP)
boost_recall <- boost_TP / (boost_TP + boost_FN)
boost_f1_score <- 2 * (boost_precision * boost_recall) / (boost_precision + boost_recall)

# SVM
svm_TP <- svm_cm["M", "M"]
svm_TN <- svm_cm["B", "B"]
svm_FP <- svm_cm["B", "M"]
svm_FN <- svm_cm["M", "B"]
svm_accuracy <- (svm_TP + svm_TN) / sum(svm_cm)
svm_precision <- svm_TP / (svm_TP + svm_FP)
svm_recall <- svm_TP / (svm_TP + svm_FN)
svm_f1_score <- 2 * (svm_precision * svm_recall) / (svm_precision + svm_recall)

# Combine Results into a Data Frame
results <- data.frame(
  Model = c("Logistic Regression", "Decision Tree", "Random Forest", "Boosting", "SVM"),
  Accuracy = c(lasso_accuracy, tree_accuracy, rf_accuracy, boost_accuracy, svm_accuracy),
  Precision = c(lasso_precision, tree_precision, rf_precision, boost_precision, svm_precision),
  Recall = c(lasso_recall, tree_recall, rf_recall, boost_recall, svm_recall),
  F1_Score = c(lasso_f1_score, tree_f1_score, rf_f1_score, boost_f1_score, svm_f1_score)
)

# Print the results
print(results)

## GRAPHS
## Summary Statistics
# Before normalization
summary_stats_before <- data.frame(
  Feature = colnames(wdbc.data[, -1]),
  Mean = colMeans(wdbc.data[, -1]),
  Median = apply(wdbc.data[, -1], 2, median),
  Min = apply(wdbc.data[, -1], 2, min),
  Max = apply(wdbc.data[, -1], 2, max),
  SD = apply(wdbc.data[, -1], 2, sd)
)
# Compute summary statistics for all features (excluding Diagnosis)
summary_stats <- data.frame(
  Feature = colnames(wdbc_scaled[, -1]),
  Mean = colMeans(wdbc_scaled[, -1]),
  Median = apply(wdbc_scaled[, -1], 2, median),
  Min = apply(wdbc_scaled[, -1], 2, min),
  Max = apply(wdbc_scaled[, -1], 2, max),
  SD = apply(wdbc_scaled[, -1], 2, sd)
)

# Preview the summary statistics
print(summary_stats)
# Visualize summary statistics
library(ggplot2)
# Bar plot of means for each feature before normalization 
ggplot(summary_stats_before, aes(x = Feature, y = Mean)) +
  geom_bar(stat = "identity", fill = "skyblue") +
  labs(title = "Mean of Each Feature", x = "Features", y = "Mean") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 90, hjust = 1))

# Bar plot of Diagnosis (Malignant vs. Benign) - CLASS DISTRIBUTION 
ggplot(wdbc.data, aes(x = Diagnosis, fill = Diagnosis)) +
  geom_bar() +
  labs(title = "Class Distribution: Malignant vs. Benign",
       x = "Diagnosis", y = "Count") +
  theme_minimal() +
  scale_fill_brewer(palette = "Set2")

# Correlation
cor_matrix <- cor(wdbc_scaled[, -1])
cor_with_diagnosis <- cor(wdbc_scaled$Diagnosis == "M", wdbc_scaled[, -1])
print(cor_with_diagnosis)

# Flatten the matrix into a named numeric vector
cor_values <- as.numeric(cor_with_diagnosis)
names(cor_values) <- colnames(cor_with_diagnosis)
# Correlation values from the dataset
cor_with_diagnosis <- c(
  Mean_Radius = 0.7300285, Mean_Texture = 0.4151853, Mean_Perimeter = 0.7426355, Mean_Area = 0.7089838, Mean_Smoothness = 0.35856, Mean_Compactness = 0.5965337, 
  Mean_Concavity = 0.6963597, Mean_Concave_points = 0.7766138, Mean_Symmetry = 0.3304986, Mean_Fractal_dimension = -0.0128376, SD_Radius = 0.5671338, 
  SD_Texture = -0.008303333, SD_Perimeter = 0.5561407, SD_Area = 0.5482359, SD_Smoothness = -0.06701601, SD_Compactness = 0.2929992, SD_Concavity = 0.2537298, 
  SD_Concave_points = 0.4080423, SD_Symmetry = -0.006521756, SD_Fractal_dimension = 0.07797242, Largest_Radius = 0.7764538, Largest_Texture = 0.4569028, 
  Largest_Perimeter = 0.7829141, Largest_Area = 0.733825, Largest_Smoothness = 0.4214649, Largest_Compactness = 0.5909982, 
  Largest_Concavity = 0.6596102, Largest_Concave_points = 0.793566, Largest_Symmetry = 0.4162943, Largest_Fractal_dimension = 0.3238722
)

# Convert to a data frame
cor_df <- data.frame(
  Feature = names(cor_with_diagnosis),
  Correlation = cor_with_diagnosis
)

# Sort by correlation (descending order)
cor_df_sorted <- cor_df[order(-cor_df$Correlation), ]

library(ggplot2)
# Bar plot of correlations
ggplot(cor_df_sorted, aes(x = reorder(Feature, Correlation), y = Correlation, fill = Correlation)) +
  geom_bar(stat = "identity") +
  coord_flip() +
  scale_fill_gradient2(low = "red", mid = "pink", high = "blue", midpoint = 0) +
  labs(title = "Feature Correlation with Diagnosis",
       x = "Features", y = "Correlation") +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5, size = 16, face = "bold"),
    axis.title = element_text(size = 12, face = "bold"),
    axis.text = element_text(size = 10)
  )

# Create a barplot 
library(ggplot2)
library(reshape2)

results_long <- melt(results, id.vars = "Model", variable.name = "Metric", value.name = "Score") # 5 models
# Create the grouped bar plot for 5 models
ggplot(results_long, aes(x = Model, y = Score, fill = Metric)) +
  geom_bar(stat = "identity", position = "dodge") +
  labs(title = "Comparison of Model Performance Metrics",
       x = "Model",
       y = "Score") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 0, hjust = 1),
        axis.title.x = element_text(face = "bold"),
        axis.title.y = element_text(face = "bold"),
        plot.title = element_text(hjust = 0.5, face = "bold", size = 14),  # centered title
        legend.position = "top",
        legend.title = element_text(face = "bold")) +
  scale_fill_brewer(palette = "Set2")

# Create heatmap function
library(ggplot2)
library(reshape2)
plot_confusion_matrix <- function(cm, model_name) {
  cm_long <- melt(cm)  # Convert matrix to long format for ggplot
  ggplot(data = cm_long, aes(x = Predicted, y = Actual, fill = value)) +
    geom_tile(color = "white") +
    geom_text(aes(label = value), color = "black", size = 6) +
    scale_fill_gradient(low = "skyblue", high = "blue") +
    labs(title = paste("Confusion Matrix -", model_name), x = "Predicted", y = "Actual") +
    theme_minimal() +
    theme(
      plot.title = element_text(hjust = 0.5, size = 16, face = "bold"),
      axis.text = element_text(size = 12),
      axis.title = element_text(size = 14, face = "bold")
    )
}
# Plot heatmap for each model
plot_confusion_matrix(lasso_hm, "Logistic Regression")
plot_confusion_matrix(tree_hm, "Decision Tree")
plot_confusion_matrix(rf_hm, "Random Forest")
plot_confusion_matrix(boosting_hm, "Boosting")
plot_confusion_matrix(svm_hm, "SVM")


# Load necessary library
library(ggplot2)
library(reshape2)  # To reshape the confusion matrices for ggplot2

# Function to plot heatmap for a confusion matrix
plot_confusion_matrix <- function(cm, model_name) {
  cm_melted <- melt(as.matrix(cm))  # Convert confusion matrix to a format suitable for ggplot
  colnames(cm_melted) <- c("Actual", "Predicted", "Count")
  ggplot(data = cm_melted, aes(x = Predicted, y = Actual, fill = Count)) +
    geom_tile(color = "white") +
    geom_text(aes(label = Count), color = "white", size = 8) +
    scale_fill_gradient(low = "lightblue", high = "blue") +
    labs(title = paste("Confusion Matrix -", model_name), x = "Predicted Class", y = "Actual Class") +
    theme_minimal() +
    theme(plot.title = element_text(hjust = 0.5, size = 14, face = "bold"))
}

# Plot heatmaps for each model
lasso_heatmap <- plot_confusion_matrix(lasso_cm, "Logistic Regression (Lasso)")
tree_heatmap <- plot_confusion_matrix(tree_cm, "Decision Tree")
rf_heatmap <- plot_confusion_matrix(rf_cm, "Random Forest")
boost_heatmap <- plot_confusion_matrix(boost_cm, "Boosting")
svm_heatmap <- plot_confusion_matrix(svm_cm, "SVM")

# Print the heatmaps
print(lasso_heatmap)
print(tree_heatmap)
print(rf_heatmap)
print(boost_heatmap)
print(svm_heatmap)

                              
