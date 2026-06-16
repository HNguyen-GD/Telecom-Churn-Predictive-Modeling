################################################################################
# Individual Case Study Project: Telco Churn
# Name: Minh Hoang Nguyen
# Date: 07/05/2026
################################################################################
library(pROC) # ROC & AUC
library(class) # KNN
library(glmnet) # LASSO
library(rpart) # Draw Decision Tree
library(rpart.plot) #Visualize the model
library(randomForest) # Random Forest
library(ada) # Boosting

##### 1. Data Preparation ######################################################
TC <- read.csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
str(TC)

# Remove 'customerID' column (c1)
TC <- TC[,-c(1)]

# Clear NA and Data type change
colSums(is.na(TC))
TC <- na.omit(TC)
TC[sapply(TC, is.character)] <- lapply(TC[sapply(TC, is.character)], as.factor)
str(TC)

# Data splitting: 80% Train / 20% Test
set.seed(1234)
train_index <- sample(1:nrow(TC), 0.8 * nrow(TC))
TC_train <- TC[train_index, ]
TC_test <- TC[-train_index, ]

# EDA
boxplot(MonthlyCharges ~ Churn, data = TC_train,
        main = "Monthly Charges vs Churn",
        xlab = "Churn ?",
        ylab = "Monthly Charges ($)",
        col = "orange")

plot(TC_train$Contract, TC_train$Churn, 
     main = "Churn Rate by Contract Type",
     xlab = "Contract Type", 
     ylab = "Churn Proportion",
     col = c("white", "orange"))

##### 2. k-NN ##################################################################
# Data Preparation for KNN - Dummy Variables
x_full <- model.matrix(Churn ~ ., data = TC)[, -1]
y_full <- TC$Churn

# Split the predictor matrix and target vector using the index
x_train <- x_full[train_index, ]
y_train <- y_full[train_index]
x_test <- x_full[-train_index, ]
y_test <- y_full[-train_index]

# Scale
train_x_scaled <- scale(x_train)
test_x_scaled  <- scale(x_test)

# Finding optimal k
k_seq <- seq(1, 50, 2)
MR_knn_seq <- rep(0, length(k_seq)) # use MR as criterion

for(i in 1:length(k_seq)){
  k_temp <- k_seq[i]
  
  # Run the KNN model using the temporary k
  knn_pred_temp <- knn(
    train = train_x_scaled, 
    test  = test_x_scaled, 
    cl    = y_train, 
    k     = k_temp
  )
  
  # Calculate MR at step i
  MR_knn_seq[i] <- mean(knn_pred_temp != y_test)
}

# lowest MR spot
k_selected <- k_seq[which.min(MR_knn_seq)]
k_selected

# Re-run the KNN model using the optimal k = 19
knn_pred <- knn(
  train = train_x_scaled,
  test  = test_x_scaled,
  cl    = y_train,
  k     = k_selected,
  prob  = TRUE 
)

# AUC for KNN (0.7512)
knn_pred_probs <- attr(knn_pred, "prob")
auc_knn <- auc(y_test, knn_pred_probs)
auc_knn

##### 3. Logistic Regression with Stepwise variable selection ##################
# Fit the full logistic regression model on training data
model_full <- glm(Churn ~ ., data = TC_train, family = "binomial")
summary(model_full)

# Fit a null model
model_null <- glm(Churn ~ 1, data = TC_train, family = "binomial")

# Stepwise Selection using BIC
model_step <- step(model_null, 
                   scope = list(lower = model_null, upper = model_full), 
                   direction = "both", 
                   k = log(nrow(TC_train)),
                   trace = FALSE)
summary(model_step)

# AUC for stepwise model (0.8621)
step_probs <- predict(model_step, newdata = TC_test, type = "response")
auc_stepwise <- auc(roc(TC_test$Churn, step_probs))
auc_stepwise

##### 4. LASSO logistic regression #############################################
# Use cv.glmnet() to find optimal lambda
set.seed(1234)
cv_lasso <- cv.glmnet(x = x_train, y = y_train, 
                      nfolds = 10, alpha = 1, family = "binomial") # Yes/No

# Report lambda.min
cv_lasso$lambda.min # 0.0004049272
cv_lasso$lambda.1se # 0.01265687
best_lambda <- cv_lasso$lambda.min
best_lambda

# Final LASSO model
lasso_final <- glmnet(x = x_train, y = y_train, 
                      alpha = 1, lambda = best_lambda, family = "binomial")

# Extract the non-zero coefficients for inclusion
lasso_coefs <- as.matrix(coef(lasso_final))
important_vars <- lasso_coefs[lasso_coefs != 0, , drop = FALSE]
important_vars

# Make predictions on 'test_data' using the LASSO model
lasso_probs <- predict(lasso_final, newx = x_test, type = "response") # For AUC

# AUC for LASSO (= 0.8666)
auc_lasso <- auc(roc(y_test, as.numeric(lasso_probs)))
auc_lasso

##### 5. Classification tree with pruning ######################################
# Classification tree
set.seed(1234)
Churn_tree <- rpart(Churn ~ ., data = TC_train, method = "class", cp = 0.005)

# Select a new CP
printcp(Churn_tree) # after three branching steps (CP value ~ 0.012)
                    # adding further branches no longer yields a significant 
                    # reduction in error but instead increases the model's complexity
plotcp(Churn_tree)
Churn_Tree_Pruned <- prune(Churn_tree, cp = 0.01)

# Plot the tree using rpart.plot
rpart.plot(Churn_Tree_Pruned, main = "Decision Tree")

# Extract predicted probabilities for the "Yes" class
prob_tree <- predict(Churn_Tree_Pruned, newdata = TC_test, type = "prob")[, 2]

# AUC for single tree (0.8246)
auc_tree <- auc(roc(TC_test$Churn, prob_tree))
auc_tree

##### 6. Random Forests ########################################################
# Fit Random Forest model (ntree=500, mtry, importance=TRUE)
set.seed(1234)
Tree_rf <- randomForest(Churn ~ ., 
                        data = TC_train, 
                        ntree = 500, 
                        importance = T)

# Display Variable Importance Plot
varImpPlot(Tree_rf, main = "Random Forest Variable Importance Plot")

# Extract predicted probabilities for the "Yes" class
prob_rf <- predict(Tree_rf, newdata = TC_test, type = "prob")[, 2]

# AUC for Random Forests (0.8508)
auc_rf <- auc(TC_test$Churn, prob_rf) 
auc_rf

##### 7. AdaBoost ##############################################################
# Fit AdaBoost model
set.seed(1234)
Tree_ada <- ada(Churn ~ ., data = TC_train)

# Extract predicted probabilities for the "Yes" class
prob_ada <- predict(Tree_ada, newdata = TC_test, type = "prob")[, 2]

# AUC for Boosting (0.8664)
auc_ada <- auc(TC_test$Churn, prob_ada)
auc_ada

##### 8. AUC Comparison Chart ##################################################
# Pick LASSO
AUCs <- c(auc_knn, auc_stepwise, auc_lasso, auc_tree, auc_rf, auc_ada)
names(AUCs) <- c("k-NN", "Step", "LASSO", "Tree", "RF", "Ada")

AUCs_sorted <- AUCs[order(AUCs, decreasing = TRUE)]

bar_plot <- barplot(AUCs_sorted, 
                  main = "Model Performance Comparison",
                  xlab = "Predictive Models", 
                  ylab = "AUC Score", 
                  col = "lightblue"
                  )
text(x = bar_plot, y = AUCs_sorted, label = round(AUCs_sorted, 4), pos = 1)

##### 9. Finding the Optimal Cutoff Probability  ###############################
# Define the sequence of probabilities and cost weights (from 0.01 to 0.99)
pcut_vec <- seq(0.01, 0.99, by = 0.01)

# Initialize empty vectors to store our misclassification rates
MR_results <- rep(0, length(pcut_vec))
WMR_results <- rep(0, length(pcut_vec))

# Define Weights from Telco
# FP cost = $20, FN cost = $200 -> 1:10
weight_FN <- 10 
weight_FP <- 1

# Execute the Greedy Search Loop
for (i in 1:length(pcut_vec)) {
  
  current_cutoff <- pcut_vec[i]
  
  # Classify based on the current cutoff
  pred_class <- as.numeric(lasso_probs > current_cutoff)
  
  # Test to numeric (1: Yes, 0: No)
  y_test_numeric <- ifelse(TC_test$Churn == "Yes", 1, 0)
  
  # Calculate Confusion Matrix elements
  TP <- sum(y_test_numeric == 1 & pred_class == 1)
  TN <- sum(y_test_numeric == 0 & pred_class == 0)
  FP <- sum(y_test_numeric == 0 & pred_class == 1)
  FN <- sum(y_test_numeric == 1 & pred_class == 0)
  
  Total_Obs <- length(y_test_numeric)
  
  # Calculate Standard Misclassification Rate (MR)
  MR_results[i] <- (FP + FN) / Total_Obs
  
  # Calculate Weighted Misclassification Rate (WMR)
  WMR_results[i] <- (weight_FP * FP + weight_FN * FN) / Total_Obs
}

# Plot result
plot(MR_results ~ pcut_vec, main = "Standard Misclassification Rate")
plot(WMR_results ~ pcut_vec, 
     xlab = "Classification Threshold",
     ylab = "Misclassification Rate",
     main = "Weighted Misclassification Rate")

# Find the threshold that minimizes MR vs. WMR
best_cutoff_MR <- pcut_vec[which.min(MR_results)]
best_cutoff_MR # 0.48
best_cutoff_WMR <- pcut_vec[which.min(WMR_results)]
best_cutoff_WMR # 0.14





