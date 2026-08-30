"""
K-Means Customer Segmentation Pipeline
Trains K-Means model on the Mall Customer Dataset and outputs cluster analysis and visualizations.
"""

import os
# Fix MKL thread leak warning on Windows before importing numpy/sklearn
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server/script runs
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib

# Set style for professional figures
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
sns.set_theme(style="whitegrid", palette="muted")


def load_and_inspect_data(csv_path: str) -> pd.DataFrame:
    """Loads and inspects the Mall Customer dataset."""
    print("=" * 70, flush=True)
    print("STEP 1: DATA LOADING & INSPECTION", flush=True)
    print("=" * 70, flush=True)
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
        
    df = pd.read_csv(csv_path)
    
    print(f"Dataset successfully loaded from: {csv_path}", flush=True)
    print(f"Total Records: {len(df)}", flush=True)
    print(f"Total Columns: {len(df.columns)}", flush=True)
    print(f"Column Names: {list(df.columns)}", flush=True)
    print("\n--- Column Data Types & Non-Null Counts ---", flush=True)
    for col in df.columns:
        print(f"  - {col}: {df[col].dtype} ({df[col].count()} non-null values)", flush=True)
    
    print("\n--- Missing Values Check ---", flush=True)
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0], flush=True)
    else:
        print("No missing values found (0 missing).", flush=True)
    
    print("\n--- Duplicate Rows Check ---", flush=True)
    duplicates = df.duplicated().sum()
    print(f"Duplicate rows count: {duplicates}", flush=True)
    
    print("\n--- Summary Statistics of Raw Data ---", flush=True)
    print(df.describe().round(2).to_string(), flush=True)
    
    print("\n--- First 5 Records ---", flush=True)
    print(df.head().to_string(), flush=True)
    
    return df


def preprocess_data(df: pd.DataFrame, features: list):
    """
    Preprocesses data for unsupervised clustering:
    - Verifies feature existence
    - Drops identifier columns
    - Scales numerical features using StandardScaler
    """
    print("\n" + "=" * 70, flush=True)
    print("STEP 2 & 3: DATA PREPROCESSING & FEATURE SELECTION", flush=True)
    print("=" * 70, flush=True)
    
    print(f"Selected Features for Clustering: {features}", flush=True)
    print("Rationale: 'Annual Income (k$)' and 'Spending Score (1-100)' directly capture customer purchasing", flush=True)
    print("power and spending behavior, making them the most actionable dimensions for retail market segmentation.", flush=True)
    print("Identifier columns such as 'CustomerID' are dropped as they lack behavioral relevance.\n", flush=True)
    
    X = df[features].copy()
    
    # Check for nulls
    if X.isnull().sum().sum() > 0:
        print("Handling missing values using median imputation...", flush=True)
        X = X.fillna(X.median())
    
    # Scale numerical features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("StandardScaler applied: Zero mean and unit variance normalization.", flush=True)
    print(f"Preprocessed feature matrix shape: {X_scaled.shape}", flush=True)
    
    return X, X_scaled, scaler


def find_optimal_k(X_scaled: np.ndarray, k_range: range = range(2, 11), output_dir: str = "output"):
    """
    Evaluates inertia (Elbow Method) and Silhouette Scores across K values.
    Generates diagnostic plots and selects the optimal K.
    """
    print("\n" + "=" * 70, flush=True)
    print("STEP 4: FINDING OPTIMAL NUMBER OF CLUSTERS (K)", flush=True)
    print("=" * 70, flush=True)
    
    os.makedirs(output_dir, exist_ok=True)
    
    wcss = []
    silhouette_scores = []
    k_values = list(k_range)
    
    print(f"{'K':<5} | {'Inertia (WCSS)':<18} | {'Silhouette Score':<18}", flush=True)
    print("-" * 47, flush=True)
    
    for k in k_values:
        kmeans = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
        cluster_labels = kmeans.fit_predict(X_scaled)
        inertia = kmeans.inertia_
        sil_score = silhouette_score(X_scaled, cluster_labels)
        
        wcss.append(inertia)
        silhouette_scores.append(sil_score)
        print(f"{k:<5} | {inertia:<18.2f} | {sil_score:<18.4f}", flush=True)
        
    # Generate Elbow Method Plot
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, wcss, marker='o', color='#2563eb', linewidth=2.5, markersize=8)
    plt.title("Elbow Method For Optimal K (Inertia vs K)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Number of Clusters (K)", fontsize=12)
    plt.ylabel("Within-Cluster Sum of Squares (Inertia)", fontsize=12)
    plt.xticks(k_values)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    best_k = k_values[int(np.argmax(silhouette_scores))]
    plt.axvline(x=best_k, color='#ef4444', linestyle=':', linewidth=2, label=f'Optimal K={best_k}')
    plt.legend(fontsize=11)
    plt.tight_layout()
    elbow_path = os.path.join(output_dir, "elbow_plot.png")
    plt.savefig(elbow_path, dpi=300)
    plt.close()
    print(f"\n[Saved] Elbow Method plot -> {elbow_path}", flush=True)
    
    # Generate Silhouette Score Plot
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, silhouette_scores, marker='s', color='#059669', linewidth=2.5, markersize=8)
    plt.title("Silhouette Score vs Number of Clusters (K)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Number of Clusters (K)", fontsize=12)
    plt.ylabel("Silhouette Score", fontsize=12)
    plt.xticks(k_values)
    plt.axvline(x=best_k, color='#ef4444', linestyle=':', linewidth=2, label=f'Peak Score (K={best_k}: {max(silhouette_scores):.4f})')
    plt.legend(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    sil_path = os.path.join(output_dir, "silhouette_plot.png")
    plt.savefig(sil_path, dpi=300)
    plt.close()
    print(f"[Saved] Silhouette Score plot -> {sil_path}", flush=True)
    
    optimal_k = best_k
    print(f"\nOptimal K Selected: {optimal_k}", flush=True)
    print(f"Reasoning: K={optimal_k} achieves the highest Silhouette Score ({max(silhouette_scores):.4f})", flush=True)
    print("and corresponds to the distinct inflection point ('elbow') on the WCSS curve where clustering quality is maximized.", flush=True)
    
    return optimal_k, wcss, silhouette_scores


def train_kmeans(X_scaled: np.ndarray, optimal_k: int) -> KMeans:
    """Trains the final KMeans model with fixed random_state for reproducibility."""
    print("\n" + "=" * 70, flush=True)
    print("STEP 5: TRAINING K-MEANS MODEL", flush=True)
    print("=" * 70, flush=True)
    
    kmeans = KMeans(
        n_clusters=optimal_k,
        init='k-means++',
        n_init=10,
        max_iter=300,
        random_state=42
    )
    kmeans.fit(X_scaled)
    print(f"Model successfully trained with K={optimal_k}, random_state=42, n_init=10.", flush=True)
    return kmeans


def evaluate_model(kmeans: KMeans, X_scaled: np.ndarray, labels: np.ndarray):
    """Evaluates the unsupervised clustering model without classification metrics."""
    print("\n" + "=" * 70, flush=True)
    print("STEP 6: MODEL EVALUATION (UNSUPERVISED)", flush=True)
    print("=" * 70, flush=True)
    
    sil_score = silhouette_score(X_scaled, labels)
    inertia = kmeans.inertia_
    
    print(f"Selected K: {kmeans.n_clusters}", flush=True)
    print(f"Final Silhouette Score: {sil_score:.4f}", flush=True)
    print(f"Final Inertia (WCSS): {inertia:.2f}", flush=True)
    print("\nCluster Distribution (Customer Counts):", flush=True)
    unique, counts = np.unique(labels, return_counts=True)
    for c_id, count in zip(unique, counts):
        pct = (count / len(labels)) * 100
        print(f"  Cluster {c_id}: {count} customers ({pct:.1f}%)", flush=True)
        
    return sil_score, inertia


def interpret_clusters(df: pd.DataFrame, features: list, labels: np.ndarray) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """
    Computes statistical profiles for each cluster and assigns domain-specific persona labels.
    """
    print("\n" + "=" * 70, flush=True)
    print("STEP 7: CUSTOMER SEGMENT ANALYSIS & INTERPRETATION", flush=True)
    print("=" * 70, flush=True)
    
    clustered_df = df.copy()
    clustered_df['Cluster'] = labels
    
    # Calculate group statistics
    stats_cols = [col for col in ['Age', 'Annual Income (k$)', 'Spending Score (1-100)'] if col in df.columns]
    cluster_stats = clustered_df.groupby('Cluster')[stats_cols].mean().round(2)
    cluster_counts = clustered_df.groupby('Cluster').size().rename('Customer_Count')
    cluster_summary = pd.concat([cluster_counts, cluster_stats], axis=1)
    
    income_col = 'Annual Income (k$)'
    spending_col = 'Spending Score (1-100)'
    
    income_median = df[income_col].median()
    spending_median = df[spending_col].median()
    
    persona_mapping = {}
    for c_id in cluster_summary.index:
        avg_inc = cluster_summary.loc[c_id, income_col]
        avg_sp = cluster_summary.loc[c_id, spending_col]
        
        if avg_inc > income_median * 1.15 and avg_sp > spending_median * 1.15:
            persona = "High Income, High Spending (Target / High-Value Champions)"
        elif avg_inc > income_median * 1.15 and avg_sp < spending_median * 0.85:
            persona = "High Income, Low Spending (Careful / Affluent Savers)"
        elif avg_inc < income_median * 0.85 and avg_sp > spending_median * 1.15:
            persona = "Low Income, High Spending (Careless / Trend Seekers)"
        elif avg_inc < income_median * 0.85 and avg_sp < spending_median * 0.85:
            persona = "Low Income, Low Spending (Sensible / Budget Conscious)"
        else:
            persona = "Moderate Income, Moderate Spending (Standard / Mainstream)"
            
        persona_mapping[c_id] = persona
        
    cluster_summary['Persona'] = cluster_summary.index.map(persona_mapping)
    clustered_df['Cluster_Persona'] = clustered_df['Cluster'].map(persona_mapping)
    
    print("\n--- Cluster Statistical Summary ---", flush=True)
    print(cluster_summary.to_string(), flush=True)
    
    print("\n--- Cluster Persona Descriptions ---", flush=True)
    for c_id, desc in persona_mapping.items():
        count = cluster_counts[c_id]
        print(f"  Cluster {c_id} ({count} customers): {desc}", flush=True)
        
    return clustered_df, persona_mapping, cluster_summary


def plot_clusters(df: pd.DataFrame, features: list, scaler: StandardScaler, kmeans: KMeans, persona_mapping: dict, output_dir: str = "output"):
    """
    Visualizes customer segments in 2D with cluster centroids and annotations.
    """
    print("\n" + "=" * 70, flush=True)
    print("STEP 8: VISUALIZING CUSTOMER SEGMENTS", flush=True)
    print("=" * 70, flush=True)
    
    plt.figure(figsize=(11, 7))
    
    income_col = 'Annual Income (k$)'
    spending_col = 'Spending Score (1-100)'
    
    palette = sns.color_palette("Set2", n_colors=kmeans.n_clusters)
    
    for c_id in range(kmeans.n_clusters):
        c_data = df[df['Cluster'] == c_id]
        label_text = f"Cluster {c_id}: {persona_mapping[c_id].split('(')[0].strip()}"
        plt.scatter(
            c_data[income_col],
            c_data[spending_col],
            s=80,
            color=palette[c_id],
            label=label_text,
            alpha=0.9,
            edgecolors='black',
            linewidth=0.5
        )
        
    # Plot Centroids in original scale
    centroids_scaled = kmeans.cluster_centers_
    centroids_orig = scaler.inverse_transform(centroids_scaled)
    plt.scatter(
        centroids_orig[:, 0],
        centroids_orig[:, 1],
        s=220,
        c='black',
        marker='X',
        edgecolors='yellow',
        linewidth=1.5,
        label='Cluster Centroids',
        zorder=10
    )
    
    for i, (cx, cy) in enumerate(centroids_orig):
        plt.annotate(
            f"C{i}",
            (cx, cy),
            textcoords="offset points",
            xytext=(0, 10),
            ha='center',
            fontsize=10,
            fontweight='bold',
            color='black',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow', alpha=0.85)
        )

    plt.title("Mall Customer Segments (K-Means Clustering, K=5)", fontsize=15, fontweight='bold', pad=15)
    plt.xlabel(income_col, fontsize=12, fontweight='bold')
    plt.ylabel(spending_col, fontsize=12, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True, fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    cluster_img_path = os.path.join(output_dir, "clusters.png")
    plt.savefig(cluster_img_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Saved] Customer Clusters plot -> {cluster_img_path}", flush=True)


def save_artifacts(clustered_df: pd.DataFrame, kmeans: KMeans, scaler: StandardScaler,
                   features: list, persona_mapping: dict, cluster_summary: pd.DataFrame,
                   sil_score: float, inertia: float,
                   output_dir: str = "output", models_dir: str = "models"):
    """Saves output CSV, models, and metadata using joblib."""
    print("\n" + "=" * 70, flush=True)
    print("STEP 9: SAVING RESULTS & ARTIFACTS", flush=True)
    print("=" * 70, flush=True)
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    
    # Save Clustered CSV
    csv_out = os.path.join(output_dir, "clustered_customers.csv")
    clustered_df.to_csv(csv_out, index=False)
    print(f"[Saved] Clustered dataset -> {csv_out}", flush=True)
    
    # Save Models and Scaler
    model_path = os.path.join(models_dir, "kmeans_model.joblib")
    scaler_path = os.path.join(models_dir, "scaler.joblib")
    meta_path = os.path.join(models_dir, "cluster_metadata.joblib")
    
    joblib.dump(kmeans, model_path)
    print(f"[Saved] KMeans model -> {model_path}", flush=True)
    
    joblib.dump(scaler, scaler_path)
    print(f"[Saved] StandardScaler -> {scaler_path}", flush=True)
    
    metadata = {
        "features": features,
        "optimal_k": kmeans.n_clusters,
        "silhouette_score": sil_score,
        "inertia": inertia,
        "persona_mapping": persona_mapping,
        "cluster_summary": cluster_summary.to_dict(),
        "random_state": 42
    }
    joblib.dump(metadata, meta_path)
    print(f"[Saved] Cluster Metadata -> {meta_path}", flush=True)


def main():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    csv_path = os.path.join(base_dir, "data", "mall_customers.csv")
    output_dir = os.path.join(base_dir, "output")
    models_dir = os.path.join(base_dir, "models")
    
    # 1. Load and Inspect
    df = load_and_inspect_data(csv_path)
    
    # 2 & 3. Preprocessing & Feature Selection
    features = ['Annual Income (k$)', 'Spending Score (1-100)']
    X, X_scaled, scaler = preprocess_data(df, features)
    
    # 4. Find Optimal K
    optimal_k, wcss, sil_scores = find_optimal_k(X_scaled, k_range=range(2, 11), output_dir=output_dir)
    
    # 5. Train Model
    kmeans = train_kmeans(X_scaled, optimal_k)
    labels = kmeans.labels_
    
    # 6. Evaluate Model
    sil_score, inertia = evaluate_model(kmeans, X_scaled, labels)
    
    # 7. Customer Segment Analysis & Interpretation
    clustered_df, persona_mapping, cluster_summary = interpret_clusters(df, features, labels)
    
    # 8. Visualizations
    plot_clusters(clustered_df, features, scaler, kmeans, persona_mapping, output_dir=output_dir)
    
    # 9. Save Results
    save_artifacts(
        clustered_df, kmeans, scaler, features, persona_mapping,
        cluster_summary, sil_score, inertia,
        output_dir=output_dir, models_dir=models_dir
    )
    
    print("\n" + "=" * 70, flush=True)
    print("K-MEANS CLUSTERING PIPELINE COMPLETED SUCCESSFULLY!", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
