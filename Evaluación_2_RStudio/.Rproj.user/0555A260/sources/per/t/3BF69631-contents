# ============================================================
# Librerías necesarias
# ============================================================
library(readr)       # Para leer CSV
library(dplyr)       # Para manipulación de datos
library(ggplot2)     # Para gráficas
library(caret)       # Para escalamiento
library(cluster)     # Para clustering

# ============================================================
# Cargar dataset
# ============================================================
df <- read_csv("C:/Users/cecil/Downloads/samsung.csv")

# Seleccionar variables a analizar
df_selected <- df %>% select(Close, Volume)

# ============================================================
# Preprocesamiento
# ============================================================
# Reemplazar valores NA con la media
df_selected <- df_selected %>% mutate(across(everything(), ~ifelse(is.na(.), mean(., na.rm=TRUE), .)))

# Escalamiento
preProc <- preProcess(df_selected, method = c("center", "scale"))
df_scaled <- predict(preProc, df_selected)

# ============================================================
# Reducción de dimensionalidad con PCA (opcional)
# ============================================================
pca_res <- prcomp(df_scaled, center = FALSE, scale. = FALSE)
df_pca <- data.frame(PCA1 = pca_res$x[,1], PCA2 = pca_res$x[,2])

# ============================================================
# Determinar número óptimo de clusters con método del codo
# ============================================================
wss <- numeric(10)
for(k in 1:10){
  km <- kmeans(df_scaled, centers = k, nstart = 25)
  wss[k] <- km$tot.withinss
}

# Gráfica del codo
plot(1:10, wss, type="b", pch=19, frame=FALSE,
     xlab="Número de clusters K",
     ylab="Inertia / WSS",
     main="Método del Codo para K-Means")

# ============================================================
# Aplicar K-Means con k elegido (ejemplo: 3)
# ============================================================
set.seed(42)
k <- 3
kmeans_res <- kmeans(df_scaled, centers = k, nstart = 25)

# Agregar clusters al dataframe
df_selected$Cluster <- factor(kmeans_res$cluster)
df_pca$Cluster <- factor(kmeans_res$cluster)

# ============================================================
# Visualización de clusters en PCA
# ============================================================
ggplot(df_pca, aes(x = PCA1, y = PCA2, color = Cluster)) +
  geom_point(size = 3, alpha = 0.6) +
  labs(title = "Clusters K-Means en 2D con PCA",
       x = "Primer componente principal",
       y = "Segundo componente principal") +
  theme_minimal()

# ============================================================
# Resumen de clusters
# ============================================================
cluster_summary <- df_selected %>%
  group_by(Cluster) %>%
  summarise(
    Close_mean = mean(Close),
    Volume_mean = mean(Volume),
    Cantidad = n()
  )

print("Resumen por cluster:")
print(cluster_summary)

