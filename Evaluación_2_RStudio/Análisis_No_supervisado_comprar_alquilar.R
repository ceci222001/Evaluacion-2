# ============================================================
# Librerías necesarias
# ============================================================
library(readr)       # Para leer CSV
library(dplyr)       # Para manipulación de datos
library(ggplot2)     # Para gráficos
library(caret)       # Para escalamiento

# ============================================================
# Cargar dataset
# ============================================================
df <- read_csv("C:/Users/cecil/Downloads/comprar_alquilar.csv")

# Revisar primeras filas
head(df)

# ============================================================
# Preprocesamiento
# ============================================================
# Convertir variables categóricas a numéricas (dummy variables)
df_encoded <- df %>%
  mutate(across(where(is.character), as.factor)) %>%
  model.matrix(~ . - 1, data = .) %>%
  as.data.frame()

# Imputar valores faltantes con la media
df_encoded <- df_encoded %>%
  mutate(across(everything(), ~ifelse(is.na(.), mean(., na.rm = TRUE), .)))

# ============================================================
# Escalamiento de los datos
# ============================================================
preProc <- preProcess(df_encoded, method = c("center", "scale"))
df_scaled <- predict(preProc, df_encoded)

# ============================================================
# PCA con escalamiento
# ============================================================
pca_res <- prcomp(df_scaled, center = FALSE, scale. = FALSE)
df_pca <- data.frame(PC1 = pca_res$x[,1], PC2 = pca_res$x[,2])

# Visualización PCA escalado
ggplot(df_pca, aes(x = PC1, y = PC2)) +
  geom_point(color = "blue", size = 3, alpha = 0.7) +
  labs(title = "PCA: 2 Componentes Principales (Con Escalamiento)",
       x = "Componente Principal 1",
       y = "Componente Principal 2") +
  theme_minimal()

# Varianza explicada
explained_variance <- pca_res$sdev^2 / sum(pca_res$sdev^2)
cat("Varianza explicada por cada componente (con escalamiento):\n")
print(explained_variance[1:2])
cat("Varianza total capturada:\n")
print(sum(explained_variance[1:2]))

# ============================================================
# PCA sin escalamiento (para comparar)
# ============================================================
pca_no_scale <- prcomp(df_encoded, center = TRUE, scale. = FALSE)
df_pca_no_scale <- data.frame(PC1 = pca_no_scale$x[,1], PC2 = pca_no_scale$x[,2])

# Visualización PCA sin escalamiento
ggplot(df_pca_no_scale, aes(x = PC1, y = PC2)) +
  geom_point(color = "red", size = 3, alpha = 0.7) +
  labs(title = "PCA: 2 Componentes Principales (Sin Escalamiento)",
       x = "Componente Principal 1",
       y = "Componente Principal 2") +
  theme_minimal()
