# Customer Segmentation using K-Means Clustering

A Machine Learning project implementing unsupervised **K-Means Clustering** on the **Mall Customer Dataset** to segment retail customers based on purchasing behavior and income profiles.

---

## 📌 Project Overview

Customer segmentation allows retail businesses to identify distinct behavioral groups among their customer base. By discovering these natural customer clusters, businesses can tailor marketing strategies, optimize promotional budgets, and enhance customer lifetime value (LTV).

### Key Features of this Implementation
- **Exploratory Data Analysis & Validation**: Rigorous schema inspection, missing value verification, and descriptive statistics.
- **Robust Preprocessing Pipeline**: Feature scaling using `StandardScaler` to prevent feature magnitude dominance during distance computation.
- **Data-Driven Cluster Optimization**: Dual validation via the **Elbow Method (WCSS/Inertia)** and **Silhouette Analysis** ($K \in [2, 10]$).
- **Domain Persona Mapping**: Automated statistical profiling assigning actionable retail persona labels to each cluster.
- **Production Artifact Serialization**: Full pipeline persistence with `joblib` for reproducible offline inference.
- **Standalone Prediction Interface**: CLI and programmatic interface for real-time customer segment inference.

---

## 🧠 What is K-Means Clustering?

**K-Means** is an unsupervised learning algorithm that partitions $n$ unlabeled observations into $K$ distinct, non-overlapping clusters. Each observation belongs to the cluster with the nearest mean (cluster centroid), acting as a prototype of the cluster.

The objective function minimizes the **Within-Cluster Sum of Squares (WCSS)** or **Inertia**:

$$\text{WCSS} = \sum_{k=1}^{K} \sum_{x_i \in C_k} \| x_i - \mu_k \|^2$$

where $\mu_k$ is the centroid of cluster $C_k$, and $x_i$ is a data point.

---

## 📊 Dataset & Features

### Dataset Source
- **Dataset**: Mall Customer Segmentation Dataset (`data/mall_customers.csv`)
- **Sample Size**: 200 records, 5 columns
- **Data Integrity**: 0 missing values, 0 duplicate records

### Column Inspection

| Column Name | Type | Role | Description |
| :--- | :--- | :--- | :--- |
| `CustomerID` | int64 | Metadata | Unique customer identifier (dropped during training) |
| `Gender` | object | Demographic | Biological gender (Male / Female) |
| `Age` | int64 | Demographic | Customer age (18 – 70) |
| `Annual Income (k$)` | int64 | Feature | Annual earning in thousands of USD ($15k – $137k) |
| `Spending Score (1-100)` | int64 | Feature | Retailer-assigned score based on purchase behavior (1 – 99) |

### Selected Features
- `Annual Income (k$)`
- `Spending Score (1-100)`

**Rationale**: In retail analytics, purchasing capacity (`Annual Income`) combined with propensity to spend (`Spending Score`) forms the fundamental two-dimensional behavioral landscape for customer segmentation. `CustomerID` is an arbitrary sequence and has been excluded to avoid noise.

---

## ⚖️ Why Feature Scaling is Essential

K-Means relies strictly on **Euclidean distance** to calculate proximity between points and cluster centers:

$$d(p, q) = \sqrt{\sum_{i=1}^{n} (p_i - q_i)^2}$$

Because features may exist on vastly different numerical ranges, unscaled features with larger magnitudes artificially dominate the distance calculations. Using `StandardScaler` normalizes each feature to have a **mean of 0** and a **standard deviation of 1**:

$$z = \frac{x - \mu}{\sigma}$$

This ensures every behavioral attribute contributes equally to distance and cluster formation.

---

## 📈 Optimal K Selection

We evaluated candidate cluster counts $K \in [2, 10]$ using two complementary metrics:

1. **Elbow Method (Inertia / WCSS)**: Measures cluster compactness. The rate of inertia decline slows significantly after $K=5$, creating a clear elbow inflection point.
2. **Silhouette Score**: Measures how well-separated and cohesive clusters are (ranges from -1 to +1). Peak silhouette score is reached at **$K=5$ ($0.5547$)**.

| K | Inertia (WCSS) | Silhouette Score |
| :---: | :---: | :---: |
| 2 | 269.69 | 0.3213 |
| 3 | 157.70 | 0.4666 |
| 4 | 108.92 | 0.4939 |
| **5** | **65.57** | **0.5547 (Optimal)** |
| 6 | 55.06 | 0.5399 |
| 7 | 44.86 | 0.5281 |
| 8 | 37.23 | 0.4552 |
| 9 | 32.39 | 0.4571 |
| 10 | 29.98 | 0.4432 |

![Elbow Plot](output/elbow_plot.png)
![Silhouette Plot](output/silhouette_plot.png)

---

## 👥 Customer Segment Interpretations

With $K=5$, customers are segmented into 5 actionable business personas:

| Cluster | Count | % Share | Avg Age | Avg Income ($k) | Avg Spending (1-100) | Persona / Target Strategy |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | 81 | 40.5% | 42.7 | $55.3k | 49.5 | **Moderate Income, Moderate Spending** (*Mainstream / Standard*) - Core stable customer base. Retain with loyalty rewards. |
| **1** | 39 | 19.5% | 32.7 | $86.5k | 82.1 | **High Income, High Spending** (*Target / High-Value Champions*) - Premium VIP target. Focus of luxury launches and exclusive events. |
| **2** | 22 | 11.0% | 25.3 | $25.7k | 79.4 | **Low Income, High Spending** (*Trend Seekers / Spenders*) - Young demographic driven by trends. Market lifestyle and impulse promotions. |
| **3** | 35 | 17.5% | 41.1 | $88.2k | 17.1 | **High Income, Low Spending** (*Affluent Savers / Careful*) - High purchasing power but conservative. Engage with value propositions and premium quality assurance. |
| **4** | 23 | 11.5% | 45.2 | $26.3k | 20.9 | **Low Income, Low Spending** (*Budget Conscious / Sensible*) - Price-sensitive shoppers. Target with budget-friendly discounts and clearance sales. |

![Clusters Plot](output/clusters.png)

---

## 📁 Project Structure

```
task2/
├── data/
│   └── mall_customers.csv          # Source Mall Customer Dataset
├── models/
│   ├── kmeans_model.joblib         # Trained Scikit-Learn KMeans model
│   ├── scaler.joblib               # Fitted StandardScaler instance
│   └── cluster_metadata.joblib     # Cluster profiles, personas & metrics
├── output/
│   ├── clustered_customers.csv     # Clustered dataset with persona labels
│   ├── elbow_plot.png              # Elbow curve visualization
│   ├── silhouette_plot.png         # Silhouette score progression plot
│   └── clusters.png                # Final 2D cluster scatter with centroids
├── src/
│   ├── __init__.py
│   ├── train.py                    # Complete end-to-end training pipeline
│   └── predict.py                  # Real-time customer inference module & CLI
├── .gitignore                      # Git ignore file
├── requirements.txt                # Python package dependencies
└── README.md                       # Comprehensive documentation
```

---

## 🚀 How to Run the Project

### 1. Install Dependencies
Ensure Python 3.9+ is installed, then run:
```bash
pip install -r requirements.txt
```

### 2. Train the Model Pipeline
Run the full training pipeline to inspect data, compute optimal $K$, train the model, evaluate metrics, generate visualizations, and save artifacts:
```bash
python src/train.py
```

### 3. Predict Customer Segments (Inference)

#### Running the Built-in Test Suite:
```bash
python src/predict.py
```

#### Predicting for a Specific Customer (CLI):
```bash
python src/predict.py --income 85 --spending 80
```
**Example Output:**
```
--- Prediction Result ---
Annual Income: $85.0k
Spending Score: 80.0/100
Cluster ID: 1
Persona: High Income, High Spending (Target / High-Value Champions)
```

#### Programmatic Usage in Python:
```python
from src.predict import predict_customer

# Predict for a high-income, high-spending customer
result = predict_customer(annual_income=90.0, spending_score=85.0)
print(f"Cluster: {result['cluster_id']}")
print(f"Persona: {result['cluster_persona']}")
```

---

## 🔬 Model Evaluation Metrics

- **Algorithm**: `KMeans(n_clusters=5, init='k-means++', n_init=10, random_state=42)`
- **Evaluation Type**: Unsupervised (No train/test split or accuracy/F1 metrics used)
- **Optimal K**: `5`
- **Silhouette Score**: `0.5547` (Strong cluster cohesion and separation)
- **Final Inertia (WCSS)**: `65.57`
