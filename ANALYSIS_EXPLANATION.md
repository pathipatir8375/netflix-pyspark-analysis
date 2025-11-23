# Netflix Dataset Analysis - Assignment Explanation

## Overview

This document explains how the PySpark analysis script (`netflix_pyspark_analysis.py`) meets the assignment requirements for **Big Data Analytics and Data Visualisation (7153CEM)**.

## Assignment Requirements Met

### 1. ✅ PySpark Usage (Exclusively)
- The entire analysis is performed using **PySpark exclusively**
- No pandas or other data processing libraries are used for analysis
- All data operations use PySpark DataFrames and SQL functions
- Machine learning uses PySpark MLlib

### 2. ✅ Data Analysis Tasks Performed

#### Task 1: Classification
- **Objective**: Predict whether a Netflix title is a "Movie" or "TV Show"
- **Algorithm**: 
  - Random Forest Classifier
  - Logistic Regression (for comparison)
- **Rationale**: 
  - Binary classification problem suitable for supervised learning
  - Demonstrates predictive modeling capabilities
  - Features like duration, release year, and genre count are good predictors
- **Results**: Model accuracy is evaluated and reported

#### Task 2: Clustering
- **Objective**: Group similar Netflix titles together
- **Algorithm**: K-Means Clustering (k=5)
- **Rationale**:
  - Unsupervised learning to discover hidden patterns
  - Groups content by similarity without prior labels
  - Helps identify content segments and trends
- **Results**: Silhouette score evaluated to measure clustering quality

### 3. ✅ Dataset Requirements
- **Source**: Netflix Titles dataset from Kaggle
- **Rows**: 8,807 (exceeds minimum of 500)
- **Columns**: 12 (exceeds minimum of 10)
- **Data Types**: Integer, Date, String (meets minimum of 3 types)
- **Accessibility**: Freely accessible CSV file

### 4. ✅ Data Preprocessing
The script includes comprehensive data preprocessing:
- Handling missing values
- Date parsing and feature extraction
- Duration extraction (minutes for movies, seasons for TV shows)
- Feature engineering (genre count, description length, etc.)
- Data type conversions

### 5. ✅ Reproducibility
- All code is included in a single, well-documented script
- Random seeds are set for reproducibility (seed=42)
- Clear step-by-step execution
- Results can be exported for verification

### 6. ✅ Code Documentation
- Comprehensive comments throughout
- Clear section headers
- Explanation of techniques used
- Rationale for each analysis task

## Script Structure

### Step 1: Spark Session Initialization
- Creates SparkSession with appropriate configuration
- Sets memory and logging parameters

### Step 2: Data Loading
- Loads CSV file into PySpark DataFrame
- Handles multi-line fields and special characters

### Step 3: Data Exploration
- Dataset schema and shape
- Missing value analysis
- Distribution analysis (content type, countries, ratings)
- Summary statistics

### Step 4: Data Preprocessing
- Date parsing and feature extraction
- Duration processing
- Feature creation (genre count, description length, etc.)
- Missing value handling

### Step 5: Feature Engineering
- Feature selection for ML models
- Feature vector assembly
- Data splitting (train/test)

### Step 6: Classification
- Random Forest Classifier training and evaluation
- Logistic Regression training and evaluation
- Accuracy metrics
- Feature importance analysis
- Sample predictions

### Step 7: Clustering
- K-Means clustering (k=5)
- Feature standardization
- Silhouette score evaluation
- Cluster analysis and interpretation

### Step 8: Results Export
- Export classification results to CSV
- Export clustering results to CSV
- Export processed dataset for Tableau

## Key Features

### Feature Engineering
The script creates several engineered features:
- `duration_unified`: Combined duration metric (minutes or scaled seasons)
- `genre_count`: Number of genres per title
- `description_length`: Length of description text
- `has_director`: Binary indicator
- `country_count`: Number of countries
- `cast_count`: Number of cast members
- `days_since_added`: Days since content was added to Netflix
- Date components: `date_added_year`, `date_added_month`

### Machine Learning Models

#### Classification Models:
1. **Random Forest Classifier**
   - 50 trees, max depth 10
   - Provides feature importance scores
   - Good for non-linear relationships

2. **Logistic Regression**
   - Linear classifier
   - Fast and interpretable
   - Baseline comparison

#### Clustering Model:
1. **K-Means Clustering**
   - 5 clusters
   - Standardized features
   - Evaluated using silhouette score

## Results Interpretation

### Classification Results
- Accuracy metrics show how well the model predicts Movie vs TV Show
- Feature importance reveals which attributes are most predictive
- Can be used to understand content characteristics

### Clustering Results
- Silhouette score indicates clustering quality
- Cluster characteristics show distinct content groups
- Helps identify content patterns and segments

## Integration with Tableau

The script exports three CSV files for Tableau visualization:
1. `classification_results/` - For classification visualizations
2. `clustering_results/` - For clustering visualizations  
3. `processed_dataset/` - For general data exploration

These files can be imported into Tableau to create:
- Classification accuracy charts
- Cluster distribution visualizations
- Feature importance charts
- Content trend analysis
- Interactive dashboards

## Technical Details

### PySpark Components Used:
- **SparkSession**: Main entry point
- **DataFrame API**: Data manipulation
- **MLlib**: Machine learning
  - VectorAssembler
  - StringIndexer
  - StandardScaler
  - RandomForestClassifier
  - LogisticRegression
  - KMeans
  - Evaluators

### Performance Considerations:
- Memory configuration (2GB driver/executor)
- Data partitioning for large datasets
- Efficient DataFrame operations
- CSV export with coalesce for single file output

## Assignment Compliance Checklist

- ✅ Uses PySpark exclusively
- ✅ Performs at least one analysis task (performs 2: classification + clustering)
- ✅ Explains choice of techniques
- ✅ Code is fully documented
- ✅ Reproducible (fixed seeds, clear steps)
- ✅ Handles dataset with required specifications
- ✅ Exports results for Tableau visualization
- ✅ All code included in script (ready for appendix)

## Next Steps

1. **Install PySpark** (see README_PYSPARK_SETUP.md)
2. **Run the script**: `python netflix_pyspark_analysis.py`
3. **Import results into Tableau** for visualization
4. **Document findings** in the assignment report
5. **Include code in appendix** with proper syntax highlighting

## Notes for Report

When writing your assignment report, be sure to:
- Explain why classification and clustering were chosen
- Discuss the results and their implications
- Critically analyze the methods used
- Include screenshots of the script execution
- Show feature importance and model performance
- Visualize results in Tableau
- Include the complete code in the appendix

