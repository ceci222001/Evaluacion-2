# ============================================================
# Cargar librerías necesarias
# ============================================================
library(readr)       # Para leer CSV
library(dplyr)       # Manipulación de datos
library(ggplot2)     # Para gráficas
library(caret)       # División de datos, modelado y GridSearch
library(pROC)        # Curva ROC
library(glmnet)      # Regularización Lasso/Ridge
library(e1071)       # Dependencia de caret

# ============================================================
# Cargar dataset
# ============================================================
df <- read_csv("C:/Users/cecil/Downloads/breast-cancer.csv")

# ============================================================
# Limpieza y preparación
# ============================================================
# Eliminar columnas innecesarias como 'id'
if("id" %in% colnames(df)){
  df <- df %>% select(-id)
}

# Convertir variable objetivo a binaria (M = 1, B = 0)
df$diagnosis <- ifelse(df$diagnosis == "M", 1, 0)

# Separar variables predictoras y objetivo
X <- df %>% select(-diagnosis)
y <- df$diagnosis

# ============================================================
# División de datos
# ============================================================
set.seed(42)
train_index <- createDataPartition(y, p = 0.8, list = FALSE)
X_train <- X[train_index, ]
X_test  <- X[-train_index, ]
y_train <- y[train_index]
y_test  <- y[-train_index]

# Escalamiento
preProc <- preProcess(X_train, method = c("center", "scale"))
X_train_scaled <- predict(preProc, X_train)
X_test_scaled  <- predict(preProc, X_test)

# ============================================================
# Modelo de regresión logística simple
# ============================================================
model <- glm(y_train ~ ., data = cbind(X_train_scaled, y_train), family = binomial)
print("Modelo entrenado correctamente ✔")

# Predicciones y métricas
y_pred_prob <- predict(model, newdata = X_test_scaled, type = "response")
y_pred <- ifelse(y_pred_prob > 0.5, 1, 0)

# Matriz de confusión
conf_matrix <- table(Predicción = y_pred, Real = y_test)
accuracy <- sum(diag(conf_matrix)) / sum(conf_matrix)
precision <- conf_matrix[2,2] / sum(conf_matrix[2,])
recall <- conf_matrix[2,2] / sum(conf_matrix[,2])
f1 <- 2 * (precision * recall) / (precision + recall)

cat("===== MÉTRICAS MODELO SIMPLE =====\n")
cat(sprintf("Accuracy:  %.4f\n", accuracy))
cat(sprintf("Precision: %.4f\n", precision))
cat(sprintf("Recall:    %.4f\n", recall))
cat(sprintf("F1-score:  %.4f\n", f1))

# ============================================================
# Matriz de confusión
# ============================================================
confusionMatrix(as.factor(y_pred), as.factor(y_test))

# ============================================================
# Curva ROC
# ============================================================
roc_obj <- roc(y_test, y_pred_prob)
plot(roc_obj, main = sprintf("Curva ROC - AUC: %.4f", auc(roc_obj)))

# ============================================================
# Importancia de características
# ============================================================
coefs <- summary(model)$coefficients[-1,1]   # excluir intercept
feature_names <- colnames(X_train_scaled)
coef_df <- data.frame(Feature = feature_names, Coef = abs(coefs))
coef_df <- coef_df[order(-coef_df$Coef), ]
top_features <- head(coef_df, 10)

ggplot(top_features, aes(x = reorder(Feature, Coef), y = Coef)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  coord_flip() +
  labs(title = "Top 10 características más importantes",
       x = "Características", y = "Valor absoluto del coeficiente") +
  theme_minimal()

# ============================================================
# Optimización de hiperparámetros (tipo GridSearch)
# ============================================================
set.seed(42)

# Control de entrenamiento: 5-fold cross-validation
train_control <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary
)

# Convertir variable objetivo a factor
y_factor <- factor(ifelse(y_train == 1, "M", "B"))

# Preparar dataset de entrenamiento escalado
train_data <- cbind(X_train_scaled, diagnosis = y_factor)

# Grid de hiperparámetros
grid <- expand.grid(
  .alpha = c(0, 1),   # 0 = ridge, 1 = lasso
  .lambda = c(0.01, 0.1, 1, 10)
)

# Entrenar modelo con glmnet
model_opt <- train(
  diagnosis ~ .,
  data = train_data,
  method = "glmnet",
  trControl = train_control,
  tuneGrid = grid,
  metric = "ROC",
  family = "binomial"
)

# Mejor modelo
print(model_opt$bestTune)

# Predicciones del modelo optimizado
y_pred_prob_opt <- predict(model_opt, newdata = X_test_scaled, type = "prob")[, "M"]
y_pred_opt <- ifelse(y_pred_prob_opt > 0.5, 1, 0)

# Métricas del modelo optimizado
conf_matrix_opt <- table(Predicción = y_pred_opt, Real = y_test)
accuracy_opt <- sum(diag(conf_matrix_opt)) / sum(conf_matrix_opt)
precision_opt <- conf_matrix_opt[2,2] / sum(conf_matrix_opt[2,])
recall_opt <- conf_matrix_opt[2,2] / sum(conf_matrix_opt[,2])
f1_opt <- 2 * (precision_opt * recall_opt) / (precision_opt + recall_opt)

cat("===== MÉTRICAS MODELO OPTIMIZADO =====\n")
cat(sprintf("Accuracy:  %.4f\n", accuracy_opt))
cat(sprintf("Precision: %.4f\n", precision_opt))
cat(sprintf("Recall:    %.4f\n", recall_opt))
cat(sprintf("F1-score:  %.4f\n", f1_opt))

