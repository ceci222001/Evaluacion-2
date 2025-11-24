# 1. Cargar librerías necesarias
library(readr)    # Para leer CSV
library(ggplot2)  # Para gráficas
library(caret)    # Para train/test split
library(Metrics)  # Para MSE

# 2. Cargar el dataset
df <- read_csv("C:/Users/cecil/Downloads/beisbol.csv")

# 3. Eliminar columna extra si existe (...1)
df <- df[, -1]

# 4. Revisar los datos
head(df)
str(df)
summary(df)

# 5. Definir variables predictoras y objetivo
X <- df$bateos
y <- df$runs

# 6. Dividir en conjunto de entrenamiento y prueba (80%-20%)
set.seed(42)
train_index <- createDataPartition(y, p = 0.8, list = FALSE)
X_train <- X[train_index]
X_test  <- X[-train_index]
y_train <- y[train_index]
y_test  <- y[-train_index]

# 7. Entrenar modelo de regresión lineal simple
train_data <- data.frame(bateos = X_train, runs = y_train)
lm_model <- lm(runs ~ bateos, data = train_data)

# 8. Hacer predicciones en el conjunto de prueba
test_data <- data.frame(bateos = X_test)
y_pred <- predict(lm_model, newdata = test_data)

# 9. Evaluación del modelo
mse_value <- mse(y_test, y_pred)
r2_value <- 1 - sum((y_test - y_pred)^2)/sum((y_test - mean(y_test))^2)
cat("Mean Squared Error (MSE):", round(mse_value, 2), "\n")
cat("R^2 Score:", round(r2_value, 2), "\n")

# 10. Gráfica 1: Dispersión de los datos reales
ggplot(df, aes(x = bateos, y = runs)) +
  geom_point(color = "blue") +
  labs(title = "Dispersión Runs vs Bateos", x = "Bateos", y = "Runs") +
  theme_minimal()

# 11. Gráfica 2: Comparación valores reales vs predichos
df_pred <- data.frame(real = y_test, pred = y_pred)
ggplot(df_pred, aes(x = real, y = pred)) +
  geom_point(color = "red") +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  labs(title = "Valores reales vs predichos", x = "Runs reales", y = "Runs predichos") +
  theme_minimal()

