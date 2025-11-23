"""
Netflix Titles Dataset Analysis using PySpark
=============================================
Assignment: Big Data Analytics and Data Visualisation (7153CEM)
Dataset: Netflix Titles (netflix_titles.csv)

This script performs comprehensive data analysis on the Netflix Titles dataset
using PySpark exclusively, as required by the assignment.

Analysis Tasks Performed:
1. Data Loading and Exploration
2. Data Preprocessing and Cleaning
3. Feature Engineering
4. Classification (Predicting Movie vs TV Show)
5. Clustering (Grouping similar content)

Author: [Your Name]
Date: [Current Date]
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, isnan, isnull, count, desc, regexp_extract, 
    split, size, length, year, month, dayofmonth, 
    to_date, datediff, current_date, lit, concat_ws,
    explode, trim
)
from pyspark.sql.types import IntegerType, DoubleType
from pyspark.ml.feature import (
    VectorAssembler, StringIndexer, OneHotEncoder, 
    StandardScaler, PCA
)
from pyspark.ml.classification import RandomForestClassifier, LogisticRegression
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, ClusteringEvaluator
from pyspark.ml import Pipeline
import sys
import matplotlib.pyplot as plt
import pandas as pd
import os

# Create output directories
for directory in ["visualizations", "classification_results", "clustering_results", "processed_dataset"]:
    if not os.path.exists(directory):
        os.makedirs(directory)

# Helper function for logging
def log_print(message):
    print(message)
    with open("analysis_report.txt", "a", encoding="utf-8") as f:
        f.write(str(message) + "\n")

# Helper function to save plots
def save_plot(fig, name):
    path = os.path.join("visualizations", f"{name}.png")
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    log_print(f"Saved visualization: {path}")

# Clear previous report
with open("analysis_report.txt", "w", encoding="utf-8") as f:
    f.write("Netflix PySpark Analysis Report\n")
    f.write("=============================\n\n")

# ============================================================================
# STEP 1: Initialize Spark Session
# ============================================================================
import os
import sys

# Configure Environment Variables for Windows
import ctypes

def get_short_path_name(long_name):
    """
    Gets the short path name (8.3 format) for a given long path.
    This is needed because Spark on Windows often fails with spaces in paths.
    """
    output_buf_size = 0
    # Get the buffer size needed
    output_buf_size = ctypes.windll.kernel32.GetShortPathNameW(long_name, None, 0)
    if output_buf_size == 0:
        return long_name # Fallback if failed
    
    output_buf = ctypes.create_unicode_buffer(output_buf_size)
    # Get the short path
    ctypes.windll.kernel32.GetShortPathNameW(long_name, output_buf, output_buf_size)
    return output_buf.value

# Set HADOOP_HOME to the local hadoop directory
# Set HADOOP_HOME to the local hadoop directory
# Use X: drive mapping to avoid spaces in path
hadoop_home = r"X:\hadoop"
if os.path.exists(hadoop_home):
    print(f"DEBUG: HADOOP_HOME set to: {hadoop_home}")
    os.environ["HADOOP_HOME"] = hadoop_home
    os.environ["hadoop.home.dir"] = hadoop_home
    # Add bin to path
    os.environ["PATH"] = os.environ["PATH"] + ";" + os.path.join(hadoop_home, "bin")

# Set JAVA_HOME to the local portable Java 17 installation
# Use X: drive mapping to avoid spaces in path
java_home = r"X:\java_env\jdk17"
if os.path.exists(java_home):
    print(f"DEBUG: JAVA_HOME set to: {java_home}")
    os.environ["JAVA_HOME"] = java_home
    # Add bin to path
    os.environ["PATH"] = os.path.join(java_home, "bin") + ";" + os.environ["PATH"]

log_print("=" * 80)
log_print("STEP 1: Initializing Spark Session")
log_print("=" * 80)

# Create SparkSession with appropriate configuration
spark = SparkSession.builder \
    .appName("Netflix_Titles_Analysis") \
    .config("spark.sql.warehouse.dir", "/tmp/spark-warehouse") \
    .config("spark.driver.memory", "2g") \
    .config("spark.executor.memory", "2g") \
    .getOrCreate()

# Set log level to reduce verbosity
spark.sparkContext.setLogLevel("WARN")

log_print("Spark Session created successfully!")
log_print(f"Spark Version: {spark.version}")
log_print(f"Spark Master: {spark.sparkContext.master}")

# ============================================================================
# STEP 2: Load Dataset
# ============================================================================
log_print("\n" + "=" * 80)
log_print("STEP 2: Loading Dataset")
log_print("=" * 80)

# Load the CSV file
csv_path = "netflix_titles.csv"

try:
    df = spark.read.csv(
        csv_path,
        header=True,
        inferSchema=True,
        escape='"',
        multiLine=True
    )
    log_print(f"Dataset loaded successfully from: {csv_path}")
except Exception as e:
    log_print(f"Error loading dataset: {e}")
    sys.exit(1)

# ============================================================================
# STEP 3: Data Exploration
# ============================================================================
print("\n" + "=" * 80)
print("STEP 3: Data Exploration")
print("=" * 80)

# Basic information about the dataset
print("\n3.1 Dataset Schema:")
df.printSchema()

print("\n3.2 Dataset Shape:")
print(f"Total Rows: {df.count()}")
print(f"Total Columns: {len(df.columns)}")

print("\n3.3 Column Names:")
for i, col_name in enumerate(df.columns, 1):
    print(f"  {i:2d}. {col_name}")

print("\n3.4 First 5 Rows:")
df.show(5, truncate=False)

print("\n3.5 Summary Statistics:")
df.describe().show()

print("\n3.6 Missing Values:")
# Helper function to count missing values safely
def count_missing(c):
    # Check if column is numeric (Double or Float) for isnan check
    is_numeric = isinstance(df.schema[c].dataType, (DoubleType, IntegerType))
    if is_numeric:
        return count(when(isnull(c) | isnan(c), c)).alias(c)
    else:
        return count(when(isnull(c), c)).alias(c)

missing_counts = df.select([count_missing(c) for c in df.columns])
missing_counts.show(vertical=True)

log_print("\n3.7 Distribution of Content Type (Movie vs TV Show):")
type_counts = df.groupBy("type").count().orderBy(desc("count"))
type_counts.show()

# Visualization: Content Type Distribution
pdf_type = type_counts.toPandas()
plt.figure(figsize=(8, 6))
plt.bar(pdf_type['type'], pdf_type['count'], color=['#E50914', '#221F1F'])
plt.title('Distribution of Content Type')
plt.xlabel('Type')
plt.ylabel('Count')
log_print("\n3.8 Top 10 Countries by Content Count:")
country_counts = df.filter(col("country").isNotNull()) \
  .select(split(col("country"), ",").alias("countries")) \
  .select(explode(col("countries")).alias("country")) \
  .withColumn("country", trim(col("country"))) \
  .groupBy("country") \
  .count() \
  .orderBy(desc("count")) \
  .limit(10)
country_counts.show()

# Visualization: Top 10 Countries
pdf_countries = country_counts.toPandas()
plt.figure(figsize=(12, 6))
plt.bar(pdf_countries['country'], pdf_countries['count'], color='#E50914')
plt.title('Top 10 Countries by Content Count')
plt.xlabel('Country')
plt.ylabel('Count')
plt.xticks(rotation=45, ha='right')
save_plot(plt.gcf(), "top_10_countries")

log_print("\n3.9 Top 10 Genres:")
# Split listed_in column and explode to get individual genres
genre_counts = df.withColumn("genre", explode(split(col("listed_in"), ", "))) \
    .groupBy("genre") \
    .count() \
    .orderBy(desc("count")) \
    .limit(10)
genre_counts.show()

# Visualization: Top 10 Genres
pdf_genres = genre_counts.toPandas()
plt.figure(figsize=(12, 6))
plt.barh(pdf_genres['genre'][::-1], pdf_genres['count'][::-1], color='#221F1F')
plt.title('Top 10 Genres')
plt.xlabel('Count')
save_plot(plt.gcf(), "top_10_genres")

log_print("\n3.10 Release Year Statistics:")
df.select("release_year").describe().show()

# Visualization: Release Year Distribution
year_counts = df.groupBy("release_year").count().orderBy("release_year").toPandas()
plt.figure(figsize=(12, 6))
plt.plot(year_counts['release_year'], year_counts['count'], marker='o', color='#E50914')
plt.title('Content Release Over Years')
plt.xlabel('Year')
plt.ylabel('Number of Titles')
plt.grid(True, alpha=0.3)
save_plot(plt.gcf(), "release_year_distribution")

# Visualization: Rating Distribution
log_print("\nGenerating Rating Distribution Chart...")
rating_counts = df.filter(col("rating").isNotNull()).groupBy("rating").count().orderBy(desc("count")).limit(15).toPandas()
plt.figure(figsize=(12, 6))
plt.bar(rating_counts['rating'], rating_counts['count'], color='#E50914')
plt.title('Distribution of Ratings')
plt.xlabel('Rating')
plt.ylabel('Count')
plt.xticks(rotation=45)
save_plot(plt.gcf(), "rating_distribution")

# ============================================================================
# STEP 4: Data Preprocessing and Cleaning
# ============================================================================
log_print("\n" + "=" * 80)
log_print("STEP 4: Data Preprocessing and Cleaning")
log_print("=" * 80)

# Create a working dataframe
df_clean = df

# 4.1 Handle date_added column - extract date components
log_print("\n4.1 Processing date_added column...")
# Use 'MMMM d, yyyy' to handle both single and double digit days (e.g. "September 9, 2021")
# Also trim whitespace to handle leading spaces (e.g. " August 4, 2017")
df_clean = df_clean.withColumn(
    "date_added_parsed",
    to_date(trim(col("date_added")), "MMMM d, yyyy")
)

# Calculate days since added (feature for analysis)
df_clean = df_clean.withColumn(
    "days_since_added",
    when(col("date_added_parsed").isNotNull(),
         datediff(current_date(), col("date_added_parsed")))
    .otherwise(None)
)

# Extract year, month, day from date_added
df_clean = df_clean.withColumn(
    "date_added_year",
    when(col("date_added_parsed").isNotNull(),
         year(col("date_added_parsed")))
    .otherwise(None)
)

df_clean = df_clean.withColumn(
    "date_added_month",
    when(col("date_added_parsed").isNotNull(),
         month(col("date_added_parsed")))
    .otherwise(None)
)

# 4.2 Extract duration features
log_print("\n4.2 Processing duration column...")
# For movies: extract minutes (e.g., "90 min" -> 90)
# For TV shows: extract seasons (e.g., "2 Seasons" -> 2)
df_clean = df_clean.withColumn(
    "duration_minutes",
    when(col("type") == "Movie",
         regexp_extract(col("duration"), r"(\d+)", 1).cast(IntegerType()))
    .otherwise(None)
)

df_clean = df_clean.withColumn(
    "duration_seasons",
    when(col("type") == "TV Show",
         regexp_extract(col("duration"), r"(\d+)", 1).cast(IntegerType()))
    .otherwise(None)
)

# Visualization: Movie Duration Distribution
log_print("\nGenerating Movie Duration Histogram...")
duration_data = df_clean.filter(col("type") == "Movie").select("duration_minutes").dropna().toPandas()
plt.figure(figsize=(10, 6))
plt.hist(duration_data['duration_minutes'], bins=30, color='#221F1F', edgecolor='white')
plt.title('Distribution of Movie Durations')
plt.xlabel('Duration (minutes)')
plt.ylabel('Number of Movies')
save_plot(plt.gcf(), "movie_duration_distribution")

# 4.3 Create feature: number of genres
print("\n4.3 Creating genre count feature...")
df_clean = df_clean.withColumn(
    "genre_count",
    when(col("listed_in").isNotNull(),
         size(split(col("listed_in"), ",")))
    .otherwise(0)
)

# 4.4 Create feature: description length
print("\n4.4 Creating description length feature...")
df_clean = df_clean.withColumn(
    "description_length",
    when(col("description").isNotNull(),
         length(col("description")))
    .otherwise(0)
)

# 4.5 Create feature: has director (binary)
print("\n4.5 Creating binary features...")
df_clean = df_clean.withColumn(
    "has_director",
    when(col("director").isNotNull(), 1).otherwise(0)
)

# 4.6 Create feature: number of countries
print("\n4.6 Creating country count feature...")
df_clean = df_clean.withColumn(
    "country_count",
    when(col("country").isNotNull(),
         size(split(col("country"), ",")))
    .otherwise(0)
)

# 4.7 Create feature: cast count (approximate)
print("\n4.7 Creating cast count feature...")
df_clean = df_clean.withColumn(
    "cast_count",
    when(col("cast").isNotNull(),
         size(split(col("cast"), ",")))
    .otherwise(0)
)

# 4.8 Fill missing values for numerical features
print("\n4.8 Handling missing values...")
df_clean = df_clean.fillna({
    "release_year": 2000,  # Default to year 2000
    "duration_minutes": 0,
    "duration_seasons": 0,
    "days_since_added": 0,
    "date_added_year": 2020,
    "date_added_month": 6,
    "genre_count": 0,
    "description_length": 0,
    "has_director": 0,
    "country_count": 0,
    "cast_count": 0
})

print("\n4.9 Preprocessed Data Sample:")
df_clean.select(
    "show_id", "type", "release_year", "duration_minutes", 
    "duration_seasons", "genre_count", "description_length",
    "has_director", "country_count", "cast_count"
).show(10)

print("\n4.10 Preprocessed Data Summary:")
df_clean.select(
    "release_year", "duration_minutes", "duration_seasons",
    "genre_count", "description_length", "country_count", "cast_count"
).describe().show()

# ============================================================================
# STEP 5: Feature Engineering for Machine Learning
# ============================================================================
print("\n" + "=" * 80)
print("STEP 5: Feature Engineering for Machine Learning")
print("=" * 80)

# Select features for ML models
ml_df = df_clean.select(
    "show_id",
    "type",  # Target variable for classification
    "release_year",
    "duration_minutes",
    "duration_seasons",
    "genre_count",
    "description_length",
    "has_director",
    "country_count",
    "cast_count",
    "date_added_year",
    "date_added_month"
)

# Create a unified duration feature (combine minutes and seasons)
ml_df = ml_df.withColumn(
    "duration_unified",
    when(col("duration_minutes") > 0, col("duration_minutes"))
    .otherwise(col("duration_seasons") * 100)  # Scale seasons to similar range
)

# Remove rows where type is null (required for classification)
ml_df = ml_df.filter(col("type").isNotNull())

print(f"\n5.1 ML Dataset Shape: {ml_df.count()} rows")

# ============================================================================
# STEP 6: Classification Task - Predict Movie vs TV Show
# ============================================================================
print("\n" + "=" * 80)
print("STEP 6: Classification Task - Predicting Movie vs TV Show")
print("=" * 80)

print("\n6.1 Rationale for Classification:")
print("Classification is chosen to predict whether a Netflix title is a 'Movie'")
print("or 'TV Show' based on its features. This is a binary classification")
print("problem suitable for demonstrating supervised learning techniques.")

# Prepare features for classification
feature_cols = [
    "release_year",
    "duration_unified",
    "genre_count",
    "description_length",
    "has_director",
    "country_count",
    "cast_count",
    "date_added_year",
    "date_added_month"
]

# Index the target variable
type_indexer = StringIndexer(
    inputCol="type",
    outputCol="type_indexed"
)

# Assemble features into a vector
assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features",
    handleInvalid="skip"
)

# Split data into training and testing sets
train_data, test_data = ml_df.randomSplit([0.7, 0.3], seed=42)

print(f"\n6.2 Training set size: {train_data.count()} rows")
print(f"6.3 Testing set size: {test_data.count()} rows")

# Method 1: Random Forest Classifier
print("\n6.4 Training Random Forest Classifier...")
rf = RandomForestClassifier(
    labelCol="type_indexed",
    featuresCol="features",
    numTrees=50,
    maxDepth=10,
    seed=42
)

# Create pipeline
rf_pipeline = Pipeline(stages=[type_indexer, assembler, rf])

# Train the model
rf_model = rf_pipeline.fit(train_data)

# Make predictions
rf_predictions = rf_model.transform(test_data)

# Evaluate the model
rf_evaluator = MulticlassClassificationEvaluator(
    labelCol="type_indexed",
    predictionCol="prediction",
    metricName="accuracy"
)

rf_accuracy = rf_evaluator.evaluate(rf_predictions)
log_print(f"\n6.5 Random Forest Accuracy: {rf_accuracy:.4f} ({rf_accuracy*100:.2f}%)")

# Visualization: Model Accuracy Comparison (Placeholder for now, will update after LR)
accuracies = {'Random Forest': rf_accuracy}

# Visualization: Confusion Matrix for Random Forest
log_print("\nGenerating Confusion Matrix for Random Forest...")
# Group by actual and predicted to get counts
cm_data = rf_predictions.groupBy("type_indexed", "prediction").count().collect()

# Initialize matrix (assuming binary classification: 0.0 and 1.0)
# We need to know which index corresponds to which label. 
# StringIndexer usually assigns 0 to most frequent (Movie) and 1 to (TV Show)
cm = [[0, 0], [0, 0]]
for row in cm_data:
    actual = int(row["type_indexed"])
    predicted = int(row["prediction"])
    if actual < 2 and predicted < 2: # Safety check
        cm[actual][predicted] = row["count"]

# Plot heatmap
plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix (Random Forest)')
plt.colorbar()
tick_marks = [0, 1]
plt.xticks(tick_marks, ['Movie', 'TV Show']) # Assuming 0=Movie, 1=TV Show based on frequency
plt.yticks(tick_marks, ['Movie', 'TV Show'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')

# Add text annotations
thresh = max(map(max, cm)) / 2.
for i in range(2):
    for j in range(2):
        plt.text(j, i, format(cm[i][j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i][j] > thresh else "black")

save_plot(plt.gcf(), "confusion_matrix_rf")

# Method 2: Logistic Regression
print("\n6.6 Training Logistic Regression Classifier...")
lr = LogisticRegression(
    labelCol="type_indexed",
    featuresCol="features",
    maxIter=100
)

lr_pipeline = Pipeline(stages=[type_indexer, assembler, lr])
lr_model = lr_pipeline.fit(train_data)
lr_predictions = lr_model.transform(test_data)

lr_evaluator = MulticlassClassificationEvaluator(
    labelCol="type_indexed",
    predictionCol="prediction",
    metricName="accuracy"
)
lr_accuracy = lr_evaluator.evaluate(lr_predictions)
log_print(f"\n6.7 Logistic Regression Accuracy: {lr_accuracy:.4f} ({lr_accuracy*100:.2f}%)")

# Visualization: Model Accuracy Comparison
accuracies['Logistic Regression'] = lr_accuracy
plt.figure(figsize=(8, 6))
plt.bar(accuracies.keys(), accuracies.values(), color=['#E50914', '#564d4d'])
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy')
plt.ylim(0, 1)
for i, v in enumerate(accuracies.values()):
    plt.text(i, v + 0.01, f"{v:.4f}", ha='center')
save_plot(plt.gcf(), "model_accuracy_comparison")

# Show sample predictions
print("\n6.8 Sample Predictions (Random Forest):")
rf_predictions.select(
    "show_id", "type", "release_year", "duration_unified",
    "prediction"
).show(20)

# Feature importance (for Random Forest)
print("\n6.9 Feature Importance (Random Forest):")
rf_model_fitted = rf_model.stages[-1]
feature_importance = rf_model_fitted.featureImportances.toArray()
feature_importance_dict = dict(zip(feature_cols, feature_importance))
sorted_importance = sorted(feature_importance_dict.items(), 
                          key=lambda x: x[1], reverse=True)
log_print("\nFeature Importance Scores:")
features = []
scores = []
for feature, importance in sorted_importance:
    log_print(f"  {feature:25s}: {importance:.4f}")
    features.append(feature)
    scores.append(importance)

# Visualization: Feature Importance
plt.figure(figsize=(10, 6))
plt.barh(features[::-1], scores[::-1], color='#E50914')
plt.title('Feature Importance (Random Forest)')
plt.xlabel('Importance Score')
save_plot(plt.gcf(), "feature_importance")

# ============================================================================
# STEP 7: Clustering Task - Group Similar Content
# ============================================================================
print("\n" + "=" * 80)
print("STEP 7: Clustering Task - Grouping Similar Content")
print("=" * 80)

print("\n7.1 Rationale for Clustering:")
print("Clustering is chosen to discover hidden patterns and group similar")
print("Netflix titles together based on their features. This unsupervised")
print("learning technique helps identify content segments without prior labels.")

# Prepare data for clustering (use all features, no target variable)
clustering_df = ml_df.select(
    "show_id",
    "release_year",
    "duration_unified",
    "genre_count",
    "description_length",
    "has_director",
    "country_count",
    "cast_count",
    "date_added_year",
    "date_added_month"
)

# Assemble features
clustering_assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features",
    handleInvalid="skip"
)

# Standardize features (important for clustering)
scaler = StandardScaler(
    inputCol="features",
    outputCol="scaled_features",
    withStd=True,
    withMean=True
)

# Apply transformations
clustering_data = clustering_assembler.transform(clustering_df)
clustering_data = scaler.fit(clustering_data).transform(clustering_data)

# K-Means Clustering
print("\n7.2 Performing K-Means Clustering (k=5)...")
kmeans = KMeans(
    featuresCol="scaled_features",
    k=5,
    seed=42,
    maxIter=20
)

kmeans_model = kmeans.fit(clustering_data)
kmeans_predictions = kmeans_model.transform(clustering_data)

# Evaluate clustering using Silhouette Score
clustering_evaluator = ClusteringEvaluator(
    featuresCol="scaled_features",
    predictionCol="prediction"
)

silhouette_score = clustering_evaluator.evaluate(kmeans_predictions)
print(f"\n7.3 Clustering Silhouette Score: {silhouette_score:.4f}")
print("(Higher score indicates better clustering, range: -1 to 1)")

# Analyze cluster characteristics
log_print("\n7.4 Cluster Characteristics:")
log_print("\nCluster Sizes:")
cluster_counts = kmeans_predictions.groupBy("prediction").count().orderBy("prediction")
cluster_counts.show()

# Visualization: Cluster Sizes
pdf_clusters = cluster_counts.toPandas()
plt.figure(figsize=(8, 6))
plt.bar(pdf_clusters['prediction'], pdf_clusters['count'], color='#E50914')
plt.title('Cluster Sizes')
plt.xlabel('Cluster ID')
plt.ylabel('Number of Titles')
plt.xticks(pdf_clusters['prediction'])
save_plot(plt.gcf(), "cluster_sizes")

# Visualization: PCA Scatter Plot for Clustering
log_print("\nGenerating PCA Scatter Plot for Clustering...")
pca = PCA(k=2, inputCol="scaled_features", outputCol="pca_features")
pca_model = pca.fit(kmeans_predictions)
pca_result = pca_model.transform(kmeans_predictions)

# Collect data for plotting (taking a sample if dataset is large, but 8k is fine)
pca_data = pca_result.select("pca_features", "prediction").sample(False, 0.5, seed=42).collect()

pca_x = [row.pca_features[0] for row in pca_data]
pca_y = [row.pca_features[1] for row in pca_data]
pca_labels = [row.prediction for row in pca_data]

plt.figure(figsize=(10, 8))
scatter = plt.scatter(pca_x, pca_y, c=pca_labels, cmap='viridis', alpha=0.6)
plt.title('Clustering Results (PCA Reduced to 2D)')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.colorbar(scatter, label='Cluster ID')
save_plot(plt.gcf(), "clustering_scatter_pca")

print("\nAverage Features by Cluster:")
cluster_stats = kmeans_predictions.groupBy("prediction").agg(
    {"release_year": "avg",
     "duration_unified": "avg",
     "genre_count": "avg",
     "description_length": "avg",
     "country_count": "avg",
     "cast_count": "avg"}
).orderBy("prediction")
cluster_stats.show()

# Show sample titles from each cluster
print("\n7.5 Sample Titles from Each Cluster:")
for cluster_id in range(5):
    print(f"\nCluster {cluster_id}:")
    cluster_samples = kmeans_predictions.filter(
        col("prediction") == cluster_id
    ).select("show_id").limit(5)
    cluster_samples.show(truncate=False)

# ============================================================================
# STEP 8: Results Summary and Export
# ============================================================================
# ============================================================================
# STEP 8: Results Summary and Export
# ============================================================================
log_print("\n" + "=" * 80)
log_print("STEP 8: Results Summary")
log_print("=" * 80)

log_print("\n8.1 Classification Results:")
log_print(f"  - Random Forest Accuracy: {rf_accuracy:.4f} ({rf_accuracy*100:.2f}%)")
log_print(f"  - Logistic Regression Accuracy: {lr_accuracy:.4f} ({lr_accuracy*100:.2f}%)")
log_print(f"  - Best Model: {'Random Forest' if rf_accuracy > lr_accuracy else 'Logistic Regression'}")

log_print("\n8.2 Clustering Results:")
log_print(f"  - Number of Clusters: 5")
log_print(f"  - Silhouette Score: {silhouette_score:.4f}")

log_print("\n8.3 Key Findings:")
log_print("  - The dataset contains both Movies and TV Shows")
log_print("  - Classification models can predict content type with reasonable accuracy")
log_print("  - Clustering reveals distinct groups of similar content")
log_print("  - Features like release_year, duration, and genre_count are important")

# Export results to CSV for Tableau visualization
log_print("\n8.4 Exporting Results for Tableau Visualization...")
try:
    # Use absolute paths for export
    base_dir = os.getcwd()
    
    # Export classification results
    output_path = os.path.join(base_dir, "classification_results")
    log_print(f"  - Exporting to: {output_path}")
    rf_predictions.select(
        "show_id", "type", "release_year", "duration_unified",
        "genre_count", "description_length", "prediction"
    ).coalesce(1).write.mode("overwrite").option("header", "true").csv(output_path)
    
    # Export clustering results
    output_path = os.path.join(base_dir, "clustering_results")
    log_print(f"  - Exporting to: {output_path}")
    kmeans_predictions.select(
        "show_id", "release_year", "duration_unified",
        "genre_count", "description_length", "prediction"
    ).coalesce(1).write.mode("overwrite").option("header", "true").csv(output_path)
    
    # Export processed dataset
    output_path = os.path.join(base_dir, "processed_dataset")
    log_print(f"  - Exporting to: {output_path}")
    df_clean.select(
        "show_id", "type", "title", "release_year", "rating",
        "duration_minutes", "duration_seasons", "genre_count",
        "country_count", "date_added_year"
    ).coalesce(1).write.mode("overwrite").option("header", "true").csv(output_path)
    
    log_print("  - Export completed successfully.")
    
except Exception as e:
    log_print(f"  - Error exporting results: {e}")

# ============================================================================
# STEP 9: Cleanup
# ============================================================================
log_print("\n" + "=" * 80)
log_print("STEP 9: Analysis Complete")
log_print("=" * 80)

log_print("\nAnalysis completed successfully!")
log_print("\nNext Steps:")
log_print("1. Review the classification and clustering results")
log_print("2. Import the exported CSV files into Tableau for visualization")
log_print("3. Create visualizations showing:")
log_print("   - Classification accuracy metrics")
log_print("   - Cluster distributions")
log_print("   - Feature importance charts")
log_print("   - Content trends over time")

# Stop Spark session
spark.stop()
log_print("\nSpark session stopped.")

