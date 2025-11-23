# PySpark Setup and Execution Guide

## Prerequisites

1. **Java JDK 8 or higher** must be installed
   - Download from: https://www.oracle.com/java/technologies/downloads/
   - Set JAVA_HOME environment variable
   - Verify installation: `java -version`

2. **Python 3.7 or higher** must be installed
   - Verify installation: `python --version`

## Installation Steps

### Step 1: Install PySpark

```bash
pip install pyspark
```

Or install from requirements.txt:

```bash
pip install -r requirements.txt
```

### Step 2: Verify Installation

```python
from pyspark.sql import SparkSession
spark = SparkSession.builder.appName("Test").getOrCreate()
print(f"Spark Version: {spark.version}")
spark.stop()
```

### Step 3: Run the Analysis Script

```bash
python netflix_pyspark_analysis.py
```

## Expected Output

The script will:
1. Initialize Spark Session
2. Load the Netflix dataset
3. Perform data exploration
4. Clean and preprocess data
5. Perform classification (Movie vs TV Show prediction)
6. Perform clustering (grouping similar content)
7. Export results to CSV files for Tableau visualization

## Output Files

After execution, the following directories will be created:
- `classification_results/` - Classification predictions
- `clustering_results/` - Clustering assignments
- `processed_dataset/` - Cleaned dataset for visualization

## Troubleshooting

### Issue: "Java not found"
- Solution: Install Java JDK and set JAVA_HOME environment variable

### Issue: "Out of memory"
- Solution: Reduce memory settings in the script or increase system RAM

### Issue: "File not found"
- Solution: Ensure `netflix_titles.csv` is in the same directory as the script

## Notes

- The script uses PySpark exclusively as required by the assignment
- All analysis tasks (classification and clustering) are performed using PySpark MLlib
- Results are exported in CSV format for Tableau visualization
- The script is fully documented and reproducible

