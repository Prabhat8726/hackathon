

# =============================================================================
# PART 1: SETUP AND DATA LOADING
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from google.colab import drive
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')

# Mount Google Drive
print("Mounting Google Drive...")
drive.mount('/content/drive')

# Load the dataset
print("Loading marketing_data from Google Drive...")
try:
    # Try different possible paths
    possible_paths = [
        '/content/drive/MyDrive/marketing_data.csv',
        '/content/drive/My Drive/marketing_data.csv',
        '/content/drive/MyDrive/marketing_data.xlsx',
        '/content/drive/My Drive/marketing_data.xlsx'
    ]

    df = None
    for path in possible_paths:
        try:
            if path.endswith('.csv'):
                df = pd.read_csv(path)
            else:
                df = pd.read_excel(path)
            print(f"Successfully loaded data from: {path}")
            break
        except:
            continue

    if df is None:
        raise Exception("Could not find marketing_data file in any expected location")

except Exception as e:
    print(f"Error loading data: {e}")
    print("Please ensure your dataset is named 'marketing_data.csv' or 'marketing_data.xlsx' in your Google Drive root folder")
    # Create sample data for demonstration
    print("Creating sample dataset for demonstration...")
    np.random.seed(42)
    n_customers = 5000

    df = pd.DataFrame({
        'customer_id': range(1, n_customers + 1),
        'purchase_date': pd.date_range('2020-01-01', periods=n_customers*2, freq='D')[:n_customers],
        'purchase_amount': np.random.exponential(100, n_customers),
        'product_category': np.random.choice(['A', 'B', 'C', 'D'], n_customers),
        'customer_age': np.random.normal(40, 15, n_customers).astype(int),
        'region': np.random.choice(['North', 'South', 'East', 'West'], n_customers)
    })

    # Add some repeat customers
    repeat_customers = np.random.choice(df['customer_id'].values, size=2000, replace=True)
    repeat_data = []
    for cust_id in repeat_customers:
        repeat_data.append({
            'customer_id': cust_id,
            'purchase_date': pd.Timestamp('2021-01-01') + pd.Timedelta(days=np.random.randint(0, 365)),
            'purchase_amount': np.random.exponential(120),
            'product_category': np.random.choice(['A', 'B', 'C', 'D']),
            'customer_age': df[df['customer_id'] == cust_id]['customer_age'].iloc[0],
            'region': df[df['customer_id'] == cust_id]['region'].iloc[0]
        })

    df = pd.concat([df, pd.DataFrame(repeat_data)], ignore_index=True)

print(f"Dataset shape: {df.shape}")
print("\nFirst few rows:")
print(df.head())

print("\nDataset info:")
print(df.info())

# =============================================================================
# PART 2: DATA PREPROCESSING & CLEANING
# =============================================================================

print("\n" + "="*50)
print("PART 2: DATA PREPROCESSING & CLEANING")
print("="*50)

# Check for missing values
print("Missing values:")
print(df.isnull().sum())

# Handle missing values
df = df.dropna()

# Ensure date column is properly formatted
date_columns = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
if date_columns:
    primary_date_col = date_columns[0]
    df[primary_date_col] = pd.to_datetime(df[primary_date_col])
    print(f"Date column '{primary_date_col}' converted to datetime")
else:
    # If no date column found, create one
    print("No date column found. Creating sample purchase_date...")
    df['purchase_date'] = pd.date_range('2020-01-01', periods=len(df), freq='D')
    primary_date_col = 'purchase_date'

# Identify customer and amount columns
customer_id_cols = [col for col in df.columns if 'id' in col.lower() and 'customer' in col.lower()]
if not customer_id_cols:
    customer_id_cols = [col for col in df.columns if 'customer' in col.lower()]
if not customer_id_cols:
    customer_id_cols = [df.columns[0]]  # Use first column as customer ID

amount_cols = [col for col in df.columns if any(word in col.lower() for word in ['amount', 'value', 'price', 'cost', 'revenue', 'sales'])]
if not amount_cols:
    # Create a dummy amount column
    df['purchase_amount'] = np.random.exponential(100, len(df))
    amount_cols = ['purchase_amount']

customer_col = customer_id_cols[0]
amount_col = amount_cols[0]

print(f"Using customer column: {customer_col}")
print(f"Using amount column: {amount_col}")
print(f"Using date column: {primary_date_col}")

# Remove duplicates
initial_shape = df.shape
df = df.drop_duplicates()
print(f"Removed {initial_shape[0] - df.shape[0]} duplicate rows")

# Handle outliers in amount column using IQR method
Q1 = df[amount_col].quantile(0.25)
Q3 = df[amount_col].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers_before = len(df)
df = df[(df[amount_col] >= lower_bound) & (df[amount_col] <= upper_bound)]
outliers_removed = outliers_before - len(df)
print(f"Removed {outliers_removed} outliers from {amount_col}")

print(f"Final dataset shape after preprocessing: {df.shape}")

# =============================================================================
# PART 3: RFM MODEL CALCULATION
# =============================================================================

print("\n" + "="*50)
print("PART 3: RFM MODEL CALCULATION")
print("="*50)

# Set analysis date (last date in dataset + 1 day)
analysis_date = df[primary_date_col].max() + timedelta(days=1)
print(f"Analysis date set to: {analysis_date}")

# Calculate RFM metrics
def calculate_rfm(df, customer_col, date_col, amount_col, analysis_date):
    """Calculate RFM metrics for each customer"""

    rfm_data = df.groupby(customer_col).agg({
        date_col: lambda x: (analysis_date - x.max()).days,  # Recency
        amount_col: ['count', 'sum']  # Frequency and Monetary
    }).reset_index()

    # Flatten column names
    rfm_data.columns = [customer_col, 'Recency', 'Frequency', 'Monetary']

    return rfm_data

# Calculate RFM
rfm_df = calculate_rfm(df, customer_col, primary_date_col, amount_col, analysis_date)

print("RFM Data Summary:")
print(rfm_df.describe())

print(f"\nRFM dataset shape: {rfm_df.shape}")
print("\nFirst few rows of RFM data:")
print(rfm_df.head())

# =============================================================================
# PART 4: EXPLORATORY DATA ANALYSIS
# =============================================================================

print("\n" + "="*50)
print("PART 4: EXPLORATORY DATA ANALYSIS")
print("="*50)

# Create visualizations for RFM distributions
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Recency distribution
axes[0, 0].hist(rfm_df['Recency'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
axes[0, 0].set_title('Distribution of Customer Recency')
axes[0, 0].set_xlabel('Days Since Last Purchase')
axes[0, 0].set_ylabel('Number of Customers')

# Frequency distribution
axes[0, 1].hist(rfm_df['Frequency'], bins=50, alpha=0.7, color='lightgreen', edgecolor='black')
axes[0, 1].set_title('Distribution of Customer Frequency')
axes[0, 1].set_xlabel('Number of Purchases')
axes[0, 1].set_ylabel('Number of Customers')

# Monetary distribution
axes[1, 0].hist(rfm_df['Monetary'], bins=50, alpha=0.7, color='salmon', edgecolor='black')
axes[1, 0].set_title('Distribution of Customer Monetary Value')
axes[1, 0].set_xlabel('Total Purchase Amount')
axes[1, 0].set_ylabel('Number of Customers')

# RFM correlation heatmap
correlation_matrix = rfm_df[['Recency', 'Frequency', 'Monetary']].corr()
im = axes[1, 1].imshow(correlation_matrix, cmap='coolwarm', aspect='auto')
axes[1, 1].set_title('RFM Correlation Matrix')
axes[1, 1].set_xticks(range(len(correlation_matrix.columns)))
axes[1, 1].set_yticks(range(len(correlation_matrix.columns)))
axes[1, 1].set_xticklabels(correlation_matrix.columns)
axes[1, 1].set_yticklabels(correlation_matrix.columns)

# Add correlation values
for i in range(len(correlation_matrix.columns)):
    for j in range(len(correlation_matrix.columns)):
        axes[1, 1].text(j, i, f'{correlation_matrix.iloc[i, j]:.2f}',
                        ha='center', va='center', fontweight='bold')

plt.colorbar(im, ax=axes[1, 1])
plt.tight_layout()
plt.show()

# Violin plots for RFM (similar to paper's Figure 3)
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Recency violin plot
axes[0].violinplot([rfm_df['Recency']], positions=[1], showmeans=True, showmedians=True)
axes[0].set_title('Distribution of Customer Recency')
axes[0].set_ylabel('Days Since Last Purchase')
axes[0].set_xticks([1])
axes[0].set_xticklabels(['Recency'])

# Frequency violin plot
axes[1].violinplot([rfm_df['Frequency']], positions=[1], showmeans=True, showmedians=True)
axes[1].set_title('Distribution of Customer Frequency')
axes[1].set_ylabel('Number of Purchases')
axes[1].set_xticks([1])
axes[1].set_xticklabels(['Frequency'])

# Monetary violin plot
axes[2].violinplot([rfm_df['Monetary']], positions=[1], showmeans=True, showmedians=True)
axes[2].set_title('Distribution of Customer Monetary Value')
axes[2].set_ylabel('Total Purchase Amount')
axes[2].set_xticks([1])
axes[2].set_xticklabels(['Monetary'])

plt.tight_layout()
plt.show()

# =============================================================================
# PART 5: DATA SCALING AND PCA
# =============================================================================

print("\n" + "="*50)
print("PART 5: DATA SCALING AND PCA")
print("="*50)

# Prepare data for clustering
rfm_features = rfm_df[['Recency', 'Frequency', 'Monetary']].copy()

# Data scaling
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_features)
rfm_scaled_df = pd.DataFrame(rfm_scaled, columns=['Recency', 'Frequency', 'Monetary'])

print("Data scaling completed.")
print("Scaled data summary:")
print(rfm_scaled_df.describe())

# Apply PCA
pca = PCA(n_components=3)
rfm_pca = pca.fit_transform(rfm_scaled)

print(f"\nPCA Explained Variance Ratio: {pca.explained_variance_ratio_}")
print(f"Cumulative Explained Variance: {np.cumsum(pca.explained_variance_ratio_)}")

# Visualize PCA
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Scree plot
axes[0].plot(range(1, len(pca.explained_variance_ratio_) + 1),
             pca.explained_variance_ratio_, 'bo-')
axes[0].set_title('PCA Scree Plot')
axes[0].set_xlabel('Principal Component')
axes[0].set_ylabel('Explained Variance Ratio')

# Cumulative variance
axes[1].plot(range(1, len(pca.explained_variance_ratio_) + 1),
             np.cumsum(pca.explained_variance_ratio_), 'ro-')
axes[1].set_title('Cumulative Explained Variance')
axes[1].set_xlabel('Principal Component')
axes[1].set_ylabel('Cumulative Explained Variance Ratio')

plt.tight_layout()
plt.show()

# =============================================================================
# PART 6: CLUSTERING ALGORITHMS
# =============================================================================

print("\n" + "="*50)
print("PART 6: CLUSTERING ALGORITHMS")
print("="*50)

# 6.1: K-Means Clustering with Elbow Method
print("6.1: K-Means Clustering with Elbow Method")

def elbow_method(data, max_k=15):
    """Find optimal number of clusters using elbow method"""
    distortions = []
    silhouette_scores = []
    K_range = range(2, max_k + 1)

    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(data)
        distortions.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(data, kmeans.labels_))

    return K_range, distortions, silhouette_scores

# Find optimal K
K_range, distortions, silhouette_scores = elbow_method(rfm_scaled)

# Plot elbow method results
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Elbow plot
axes[0].plot(K_range, distortions, 'bo-')
axes[0].set_title('Elbow Method for Optimal K')
axes[0].set_xlabel('Number of Clusters (K)')
axes[0].set_ylabel('Distortion (Within-Cluster Sum of Squares)')
axes[0].grid(True)

# Silhouette scores
axes[1].plot(K_range, silhouette_scores, 'ro-')
axes[1].set_title('Silhouette Scores for Different K')
axes[1].set_xlabel('Number of Clusters (K)')
axes[1].set_ylabel('Silhouette Score')
axes[1].grid(True)

plt.tight_layout()
plt.show()

# Find optimal K (elbow point)
optimal_k = K_range[np.argmax(silhouette_scores)]
print(f"Optimal K based on highest silhouette score: {optimal_k}")

# Apply K-Means with optimal K
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(rfm_scaled)

# Calculate metrics for K-Means
kmeans_silhouette = silhouette_score(rfm_scaled, kmeans_labels)
kmeans_davies_bouldin = davies_bouldin_score(rfm_scaled, kmeans_labels)

print(f"K-Means Results (K={optimal_k}):")
print(f"Silhouette Score: {kmeans_silhouette:.4f}")
print(f"Davies-Bouldin Index: {kmeans_davies_bouldin:.4f}")

# 6.2: DBSCAN Clustering
print("\n6.2: DBSCAN Clustering")

def optimize_dbscan(data, eps_range, min_samples_range):
    """Find optimal DBSCAN parameters"""
    best_score = -1
    best_params = {}
    results = []

    print("Testing DBSCAN parameters...")
    total_combinations = len(eps_range) * len(min_samples_range)
    current = 0

    for eps in eps_range:
        for min_samples in min_samples_range:
            current += 1
            if current % 20 == 0:  # Progress indicator
                print(f"Progress: {current}/{total_combinations}")

            try:
                dbscan = DBSCAN(eps=eps, min_samples=min_samples)
                labels = dbscan.fit_predict(data)

                # Count unique clusters (excluding noise -1)
                unique_labels = set(labels)
                n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
                n_noise = np.sum(labels == -1)

                # Skip if no clusters, only one cluster, or too many clusters
                if n_clusters < 2 or n_clusters > 10:
                    continue

                # Only calculate silhouette score if we have valid clusters
                mask = labels != -1  # Exclude noise points
                n_valid_points = np.sum(mask)

                # Need at least 2 points per cluster on average for valid silhouette score
                if n_valid_points < 2 * n_clusters:
                    continue

                # Calculate silhouette score (excluding noise points)
                if n_valid_points > 1 and n_clusters > 1:
                    valid_labels = labels[mask]
                    valid_data = data[mask]

                    # Additional check: ensure each cluster has at least 2 points
                    cluster_counts = np.bincount(valid_labels + 1)[1:]  # +1 to handle 0-indexed clusters
                    if np.min(cluster_counts) < 2:
                        continue

                    score = silhouette_score(valid_data, valid_labels)

                    results.append({
                        'eps': eps,
                        'min_samples': min_samples,
                        'silhouette_score': score,
                        'n_clusters': n_clusters,
                        'n_noise': n_noise,
                        'n_valid_points': n_valid_points
                    })

                    if score > best_score:
                        best_score = score
                        best_params = {'eps': eps, 'min_samples': min_samples}

            except Exception as e:
                # Skip invalid parameter combinations
                continue

    print(f"Tested {len(results)} valid parameter combinations")
    return best_params, results

# Optimize DBSCAN parameters
eps_range = np.arange(0.3, 2.0, 0.1)
min_samples_range = range(3, 20)

print("Optimizing DBSCAN parameters...")
best_dbscan_params, dbscan_results = optimize_dbscan(rfm_scaled, eps_range, min_samples_range)

if best_dbscan_params:
    print(f"Best DBSCAN parameters: {best_dbscan_params}")

    # Apply DBSCAN with optimal parameters
    dbscan = DBSCAN(eps=best_dbscan_params['eps'],
                    min_samples=best_dbscan_params['min_samples'])
    dbscan_labels = dbscan.fit_predict(rfm_scaled)

    # Calculate metrics for DBSCAN
    mask = dbscan_labels != -1
    if np.sum(mask) > 1:
        dbscan_silhouette = silhouette_score(rfm_scaled[mask], dbscan_labels[mask])
        dbscan_davies_bouldin = davies_bouldin_score(rfm_scaled[mask], dbscan_labels[mask])
    else:
        dbscan_silhouette = -1
        dbscan_davies_bouldin = float('inf')

    n_clusters_dbscan = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
    n_noise = np.sum(dbscan_labels == -1)

    print(f"DBSCAN Results:")
    print(f"Number of clusters: {n_clusters_dbscan}")
    print(f"Number of noise points: {n_noise}")
    print(f"Silhouette Score: {dbscan_silhouette:.4f}")
    print(f"Davies-Bouldin Index: {dbscan_davies_bouldin:.4f}")
else:
    print("Could not find optimal DBSCAN parameters. Using default K-Means results.")
    dbscan_labels = kmeans_labels
    dbscan_silhouette = kmeans_silhouette
    dbscan_davies_bouldin = kmeans_davies_bouldin

# =============================================================================
# PART 7: COMPARISON AND EVALUATION
# =============================================================================

print("\n" + "="*50)
print("PART 7: CLUSTERING COMPARISON AND EVALUATION")
print("="*50)

# Create comparison table
comparison_df = pd.DataFrame({
    'Algorithm': ['K-Means', 'DBSCAN'],
    'Silhouette_Score': [kmeans_silhouette, dbscan_silhouette],
    'Davies_Bouldin_Index': [kmeans_davies_bouldin, dbscan_davies_bouldin],
    'N_Clusters': [optimal_k, n_clusters_dbscan if 'n_clusters_dbscan' in locals() else optimal_k]
})

print("Clustering Algorithm Comparison:")
print(comparison_df)

# Choose best algorithm based on silhouette score
if dbscan_silhouette > kmeans_silhouette:
    print(f"\nDBSCAN performs better (Silhouette Score: {dbscan_silhouette:.4f})")
    final_labels = dbscan_labels
    best_algorithm = "DBSCAN"
else:
    print(f"\nK-Means performs better (Silhouette Score: {kmeans_silhouette:.4f})")
    final_labels = kmeans_labels
    best_algorithm = "K-Means"

# Add cluster labels to original data
rfm_df['Cluster'] = final_labels

# =============================================================================
# PART 8: CLUSTER VISUALIZATION
# =============================================================================

print("\n" + "="*50)
print("PART 8: CLUSTER VISUALIZATION")
print("="*50)

# 3D scatter plot of clusters
fig = plt.figure(figsize=(15, 12))

# 3D plot of original RFM data
ax1 = fig.add_subplot(221, projection='3d')
scatter = ax1.scatter(rfm_df['Recency'], rfm_df['Frequency'], rfm_df['Monetary'],
                     c=final_labels, cmap='viridis', alpha=0.6)
ax1.set_xlabel('Recency')
ax1.set_ylabel('Frequency')
ax1.set_zlabel('Monetary')
ax1.set_title(f'3D Cluster Visualization ({best_algorithm})')

# 2D plots
ax2 = fig.add_subplot(222)
scatter2 = ax2.scatter(rfm_df['Recency'], rfm_df['Frequency'], c=final_labels, cmap='viridis', alpha=0.6)
ax2.set_xlabel('Recency')
ax2.set_ylabel('Frequency')
ax2.set_title('Recency vs Frequency')

ax3 = fig.add_subplot(223)
scatter3 = ax3.scatter(rfm_df['Recency'], rfm_df['Monetary'], c=final_labels, cmap='viridis', alpha=0.6)
ax3.set_xlabel('Recency')
ax3.set_ylabel('Monetary')
ax3.set_title('Recency vs Monetary')

ax4 = fig.add_subplot(224)
scatter4 = ax4.scatter(rfm_df['Frequency'], rfm_df['Monetary'], c=final_labels, cmap='viridis', alpha=0.6)
ax4.set_xlabel('Frequency')
ax4.set_ylabel('Monetary')
ax4.set_title('Frequency vs Monetary')

plt.tight_layout()
plt.show()

# Cluster distribution
plt.figure(figsize=(10, 6))
cluster_counts = rfm_df['Cluster'].value_counts().sort_index()
plt.bar(cluster_counts.index, cluster_counts.values, alpha=0.7, color='steelblue')
plt.title('Distribution of Customers per Cluster')
plt.xlabel('Cluster')
plt.ylabel('Number of Customers')
plt.xticks(cluster_counts.index)
for i, v in enumerate(cluster_counts.values):
    plt.text(cluster_counts.index[i], v + 0.5, str(v), ha='center', va='bottom')
plt.show()

# =============================================================================
# PART 9: CLUSTER ANALYSIS AND INTERPRETATION
# =============================================================================

print("\n" + "="*50)
print("PART 9: CLUSTER ANALYSIS AND INTERPRETATION")
print("="*50)

# Calculate cluster statistics
cluster_summary = rfm_df.groupby('Cluster').agg({
    'Recency': ['mean', 'median', 'std'],
    'Frequency': ['mean', 'median', 'std'],
    'Monetary': ['mean', 'median', 'std'],
    customer_col: 'count'
}).round(2)

cluster_summary.columns = [f'{col[0]}_{col[1]}' for col in cluster_summary.columns]
cluster_summary = cluster_summary.rename(columns={f'{customer_col}_count': 'Customer_Count'})

print("Cluster Summary Statistics:")
print(cluster_summary)

# Create RFM profile for each cluster
def categorize_rfm_scores(df):
    """Categorize RFM scores into Low, Medium, High based on quantiles"""
    # Calculate quantiles for each metric
    recency_q33, recency_q66 = df['Recency'].quantile([0.33, 0.66])
    frequency_q33, frequency_q66 = df['Frequency'].quantile([0.33, 0.66])
    monetary_q33, monetary_q66 = df['Monetary'].quantile([0.33, 0.66])

    # Categorize (Note: For recency, lower is better, so we reverse the logic)
    def categorize_recency(x):
        if x <= recency_q33:
            return 'Latest'
        elif x <= recency_q66:
            return 'Middle'
        else:
            return 'Longest'

    def categorize_frequency(x):
        if x <= frequency_q33:
            return 'Low'
        elif x <= frequency_q66:
            return 'Medium'
        else:
            return 'High'

    def categorize_monetary(x):
        if x <= monetary_q33:
            return 'Low'
        elif x <= monetary_q66:
            return 'Medium'
        else:
            return 'High'

    return categorize_recency, categorize_frequency, categorize_monetary

# Get categorization functions
cat_recency, cat_frequency, cat_monetary = categorize_rfm_scores(rfm_df)

# Create cluster profiles
cluster_profiles = {}
unique_clusters = sorted([c for c in rfm_df['Cluster'].unique() if c != -1])

for cluster in unique_clusters:
    cluster_data = rfm_df[rfm_df['Cluster'] == cluster]

    avg_recency = cluster_data['Recency'].mean()
    avg_frequency = cluster_data['Frequency'].mean()
    avg_monetary = cluster_data['Monetary'].mean()

    profile = {
        'Cluster': cluster,
        'Size': len(cluster_data),
        'Size_Percentage': len(cluster_data) / len(rfm_df) * 100,
        'Avg_Recency': avg_recency,
        'Avg_Frequency': avg_frequency,
        'Avg_Monetary': avg_monetary,
        'Recency_Category': cat_recency(avg_recency),
        'Frequency_Category': cat_frequency(avg_frequency),
        'Monetary_Category': cat_monetary(avg_monetary)
    }

    cluster_profiles[cluster] = profile

# Display cluster profiles
print("\nDetailed Cluster Profiles:")
for cluster, profile in cluster_profiles.items():
    print(f"\n--- Cluster {cluster} ---")
    print(f"Size: {profile['Size']} customers ({profile['Size_Percentage']:.1f}%)")
    print(f"Recency: {profile['Avg_Recency']:.1f} days ({profile['Recency_Category']})")
    print(f"Frequency: {profile['Avg_Frequency']:.1f} purchases ({profile['Frequency_Category']})")
    print(f"Monetary: ${profile['Avg_Monetary']:.2f} ({profile['Monetary_Category']})")

# =============================================================================
# PART 10: CUSTOMER SEGMENT NAMING AND MARKETING STRATEGIES
# =============================================================================

print("\n" + "="*50)
print("PART 10: CUSTOMER SEGMENT NAMING AND MARKETING STRATEGIES")
print("="*50)

def assign_customer_segment_names(profiles):
    """Assign meaningful names and strategies to customer segments"""
    segments = {}

    for cluster, profile in profiles.items():
        recency = profile['Recency_Category']
        frequency = profile['Frequency_Category']
        monetary = profile['Monetary_Category']

        # Determine segment name and strategy based on RFM profile
        if recency == 'Latest' and frequency == 'High' and monetary == 'High':
            name = "Champions"
            strategy = "Reward them. They are your best customers who buy often and spend the most."

        elif recency == 'Latest' and frequency == 'Medium' and monetary == 'High':
            name = "Loyal Customers"
            strategy = "Up-sell higher value products and recommend other products."

        elif recency == 'Latest' and frequency == 'Low' and monetary == 'High':
            name = "Big Spenders"
            strategy = "Create loyalty programs to encourage more frequent purchases."

        elif recency == 'Middle' and frequency == 'High' and monetary in ['High', 'Medium']:
            name = "At Risk"
            strategy = "Send personalized reactivation campaigns to bring them back."

        elif recency == 'Latest' and frequency in ['Low', 'Medium'] and monetary == 'Low':
            name = "New Customers"
            strategy = "Provide on-boarding support and targeted marketing to increase engagement."

        elif recency == 'Middle' and frequency == 'Low' and monetary in ['Low', 'Medium']:
            name = "Potential Loyalists"
            strategy = "Offer membership programs and exclusive deals to increase loyalty."

        elif recency == 'Longest' and frequency == 'Low' and monetary == 'Low':
            name = "Lost Customers"
            strategy = "Revive interest with win-back campaigns and special offers."

        elif recency == 'Longest' and frequency == 'High' and monetary == 'Low':
            name = "Cannot Lose Them"
            strategy = "Win them back via renewals, helpful products, and special recognition."

        elif recency in ['Middle', 'Longest'] and frequency == 'Medium' and monetary == 'Medium':
            name = "Hibernating"
            strategy = "Create brand awareness campaigns and targeted reactivation offers."

        else:
            # Default naming based on dominant characteristics
            if monetary == 'High':
                name = "High Value"
                strategy = "Focus on retention and premium service offerings."
            elif frequency == 'High':
                name = "Frequent Buyers"
                strategy = "Cross-sell and up-sell opportunities."
            elif recency == 'Latest':
                name = "Recent Customers"
                strategy = "Nurture relationship and encourage repeat purchases."
            else:
                name = f"Cluster {cluster}"
                strategy = "Develop targeted marketing based on specific cluster characteristics."

        segments[cluster] = {
            'name': name,
            'strategy': strategy,
            'profile': profile
        }

    return segments

# Assign segment names and strategies
customer_segments = assign_customer_segment_names(cluster_profiles)

# Display customer segments with strategies
print("Customer Segments and Marketing Strategies:")
print("="*60)

for cluster, segment in customer_segments.items():
    profile = segment['profile']
    print(f"\n🎯 CLUSTER {cluster}: {segment['name'].upper()}")
    print("-" * 50)
    print(f"📊 Profile:")
    print(f"   • Size: {profile['Size']} customers ({profile['Size_Percentage']:.1f}%)")
    print(f"   • Recency: {profile['Avg_Recency']:.1f} days ({profile['Recency_Category']})")
    print(f"   • Frequency: {profile['Avg_Frequency']:.1f} purchases ({profile['Frequency_Category']})")
    print(f"   • Monetary: ${profile['Avg_Monetary']:.2f} ({profile['Monetary_Category']})")
    print(f"📈 Strategy: {segment['strategy']}")

# Create summary table for segments
segment_summary = pd.DataFrame([
    {
        'Cluster': cluster,
        'Segment_Name': segment['name'],
        'Customer_Count': segment['profile']['Size'],
        'Percentage': f"{segment['profile']['Size_Percentage']:.1f}%",
        'Recency_Profile': segment['profile']['Recency_Category'],
        'Frequency_Profile': segment['profile']['Frequency_Category'],
        'Monetary_Profile': segment['profile']['Monetary_Category'],
        'Strategy_Summary': segment['strategy'][:50] + "..." if len(segment['strategy']) > 50 else segment['strategy']
    }
    for cluster, segment in customer_segments.items()
])

print(f"\n{segment_summary.to_string(index=False)}")

# =============================================================================
# PART 11: ADVANCED VISUALIZATIONS
# =============================================================================

print("\n" + "="*50)
print("PART 11: ADVANCED VISUALIZATIONS")
print("="*50)

# Create parallel coordinates plot (similar to paper's Figure 13)
def create_parallel_coordinates_plot():
    """Create parallel coordinates plot for RFM analysis"""

    # Normalize data for better visualization
    rfm_normalized = rfm_df.copy()
    for col in ['Recency', 'Frequency', 'Monetary']:
        rfm_normalized[col] = (rfm_df[col] - rfm_df[col].min()) / (rfm_df[col].max() - rfm_df[col].min())

    fig, ax = plt.subplots(figsize=(12, 8))

    # Define colors for each cluster
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_clusters)))

    for i, cluster in enumerate(unique_clusters):
        cluster_data = rfm_normalized[rfm_normalized['Cluster'] == cluster]

        for idx, row in cluster_data.iterrows():
            ax.plot(['Recency', 'Frequency', 'Monetary'],
                   [row['Recency'], row['Frequency'], row['Monetary']],
                   color=colors[i], alpha=0.1)

    # Add cluster means
    for i, cluster in enumerate(unique_clusters):
        cluster_data = rfm_normalized[rfm_normalized['Cluster'] == cluster]
        means = [cluster_data['Recency'].mean(),
                cluster_data['Frequency'].mean(),
                cluster_data['Monetary'].mean()]

        ax.plot(['Recency', 'Frequency', 'Monetary'], means,
               color=colors[i], linewidth=3, label=f'Cluster {cluster}')

    ax.set_title('Parallel Coordinates Plot - RFM Analysis by Cluster')
    ax.set_ylabel('Normalized Values')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

create_parallel_coordinates_plot()

# Cluster composition heatmap
plt.figure(figsize=(12, 8))

# Create a pivot table for RFM categories by cluster
rfm_categories = rfm_df.copy()
cat_recency, cat_frequency, cat_monetary = categorize_rfm_scores(rfm_df)

rfm_categories['Recency_Cat'] = rfm_categories['Recency'].apply(cat_recency)
rfm_categories['Frequency_Cat'] = rfm_categories['Frequency'].apply(cat_frequency)
rfm_categories['Monetary_Cat'] = rfm_categories['Monetary'].apply(cat_monetary)

# Create composition matrix
composition_data = []
for cluster in unique_clusters:
    cluster_data = rfm_categories[rfm_categories['Cluster'] == cluster]

    composition_data.append([
        cluster,
        (cluster_data['Recency_Cat'] == 'Latest').sum() / len(cluster_data),
        (cluster_data['Recency_Cat'] == 'Middle').sum() / len(cluster_data),
        (cluster_data['Recency_Cat'] == 'Longest').sum() / len(cluster_data),
        (cluster_data['Frequency_Cat'] == 'High').sum() / len(cluster_data),
        (cluster_data['Frequency_Cat'] == 'Medium').sum() / len(cluster_data),
        (cluster_data['Frequency_Cat'] == 'Low').sum() / len(cluster_data),
        (cluster_data['Monetary_Cat'] == 'High').sum() / len(cluster_data),
        (cluster_data['Monetary_Cat'] == 'Medium').sum() / len(cluster_data),
        (cluster_data['Monetary_Cat'] == 'Low').sum() / len(cluster_data)
    ])

composition_df = pd.DataFrame(composition_data,
                             columns=['Cluster', 'R_Latest', 'R_Middle', 'R_Longest',
                                    'F_High', 'F_Medium', 'F_Low',
                                    'M_High', 'M_Medium', 'M_Low'])

# Plot heatmap
plt.figure(figsize=(14, 8))
heatmap_data = composition_df.set_index('Cluster')
sns.heatmap(heatmap_data, annot=True, cmap='YlOrRd', fmt='.2f',
           cbar_kws={'label': 'Proportion of Customers'})
plt.title('Cluster Composition Heatmap - RFM Categories')
plt.xlabel('RFM Categories')
plt.ylabel('Clusters')
plt.tight_layout()
plt.show()

# =============================================================================
# PART 12: BUSINESS INSIGHTS AND RECOMMENDATIONS
# =============================================================================

print("\n" + "="*50)
print("PART 12: BUSINESS INSIGHTS AND RECOMMENDATIONS")
print("="*50)

# Calculate key business metrics
total_customers = len(rfm_df)
total_revenue = rfm_df['Monetary'].sum()
avg_order_value = rfm_df['Monetary'].mean()
avg_purchase_frequency = rfm_df['Frequency'].mean()

print("📈 BUSINESS INSIGHTS SUMMARY")
print("="*40)
print(f"Total Customers Analyzed: {total_customers:,}")
print(f"Total Revenue: ${total_revenue:,.2f}")
print(f"Average Customer Value: ${avg_order_value:.2f}")
print(f"Average Purchase Frequency: {avg_purchase_frequency:.1f}")

# Segment value analysis
print(f"\n💰 SEGMENT VALUE ANALYSIS")
print("="*40)

segment_values = {}
for cluster, segment in customer_segments.items():
    cluster_data = rfm_df[rfm_df['Cluster'] == cluster]

    segment_revenue = cluster_data['Monetary'].sum()
    segment_customers = len(cluster_data)
    revenue_per_customer = segment_revenue / segment_customers
    revenue_percentage = (segment_revenue / total_revenue) * 100

    segment_values[cluster] = {
        'name': segment['name'],
        'revenue': segment_revenue,
        'customers': segment_customers,
        'revenue_per_customer': revenue_per_customer,
        'revenue_percentage': revenue_percentage
    }

    print(f"\n{segment['name']} (Cluster {cluster}):")
    print(f"  • Customers: {segment_customers:,} ({segment_customers/total_customers*100:.1f}%)")
    print(f"  • Revenue: ${segment_revenue:,.2f} ({revenue_percentage:.1f}%)")
    print(f"  • Revenue per Customer: ${revenue_per_customer:.2f}")

# Top segments by revenue
top_segments = sorted(segment_values.items(),
                     key=lambda x: x[1]['revenue'], reverse=True)

print(f"\n🏆 TOP REVENUE-GENERATING SEGMENTS")
print("="*40)
for i, (cluster, data) in enumerate(top_segments[:3], 1):
    print(f"{i}. {data['name']}: ${data['revenue']:,.2f} ({data['revenue_percentage']:.1f}%)")

# Priority recommendations
print(f"\n🎯 PRIORITY RECOMMENDATIONS")
print("="*40)

recommendations = []

# Find highest value segments
high_value_segments = [seg for seg in segment_values.values()
                      if seg['revenue_percentage'] > 15]

if high_value_segments:
    top_segment = max(high_value_segments, key=lambda x: x['revenue_percentage'])
    recommendations.append(f"1. FOCUS ON {top_segment['name'].upper()}: This segment generates {top_segment['revenue_percentage']:.1f}% of total revenue. Prioritize retention strategies.")

# Find segments needing attention
at_risk_segments = [seg for cluster, seg in customer_segments.items()
                   if 'At Risk' in seg['name'] or 'Lost' in seg['name']]

if at_risk_segments:
    recommendations.append("2. IMMEDIATE ACTION NEEDED: Implement win-back campaigns for at-risk and lost customers to prevent further churn.")

# Find growth opportunities
new_customer_segments = [seg for cluster, seg in customer_segments.items()
                        if 'New' in seg['name'] or 'Potential' in seg['name']]

if new_customer_segments:
    recommendations.append("3. GROWTH OPPORTUNITY: Focus on converting new and potential customers into loyal, high-value segments.")

# Display recommendations
for rec in recommendations:
    print(rec)

if not recommendations:
    print("1. BALANCED PORTFOLIO: Your customer segments show a balanced distribution.")
    print("2. MAINTAIN ENGAGEMENT: Continue current strategies while monitoring segment migration.")
    print("3. OPTIMIZE HIGH-VALUE: Focus resources on your highest-value customer segments.")

# =============================================================================
# PART 13: EXPORT RESULTS
# =============================================================================

print("\n" + "="*50)
print("PART 13: EXPORT RESULTS")
print("="*50)

# Create comprehensive results dataframe
results_df = rfm_df.copy()
results_df['Segment_Name'] = results_df['Cluster'].map(
    {cluster: segment['name'] for cluster, segment in customer_segments.items()}
)
results_df['Marketing_Strategy'] = results_df['Cluster'].map(
    {cluster: segment['strategy'] for cluster, segment in customer_segments.items()}
)

# Add RFM categories
cat_recency, cat_frequency, cat_monetary = categorize_rfm_scores(rfm_df)
results_df['Recency_Category'] = results_df['Recency'].apply(cat_recency)
results_df['Frequency_Category'] = results_df['Frequency'].apply(cat_frequency)
results_df['Monetary_Category'] = results_df['Monetary'].apply(cat_monetary)

# Create summary statistics
summary_stats = pd.DataFrame([
    {
        'Metric': 'Total Customers',
        'Value': f"{total_customers:,}"
    },
    {
        'Metric': 'Total Revenue',
        'Value': f"${total_revenue:,.2f}"
    },
    {
        'Metric': 'Average Customer Value',
        'Value': f"${avg_order_value:.2f}"
    },
    {
        'Metric': 'Average Purchase Frequency',
        'Value': f"{avg_purchase_frequency:.1f}"
    },
    {
        'Metric': 'Best Performing Algorithm',
        'Value': best_algorithm
    },
    {
        'Metric': 'Number of Segments',
        'Value': str(len(unique_clusters))
    }
])

# Save results to Google Drive
try:
    results_df.to_csv('/content/drive/MyDrive/customer_segmentation_results.csv', index=False)
    segment_summary.to_csv('/content/drive/MyDrive/segment_summary.csv', index=False)
    summary_stats.to_csv('/content/drive/MyDrive/analysis_summary.csv', index=False)

    print("✅ Results exported successfully to Google Drive:")
    print("   • customer_segmentation_results.csv - Complete customer data with segments")
    print("   • segment_summary.csv - Segment profiles and strategies")
    print("   • analysis_summary.csv - Overall analysis statistics")

except Exception as e:
    print(f"❌ Error saving to Google Drive: {e}")
    print("Results are available in the notebook variables:")
    print("   • results_df - Complete results")
    print("   • segment_summary - Segment summary")
    print("   • customer_segments - Detailed segment information")

# Display final results sample
print(f"\n📋 SAMPLE OF FINAL RESULTS")
print("="*40)
print(results_df[['Recency', 'Frequency', 'Monetary', 'Cluster', 'Segment_Name']].head(10))

print(f"\n🎉 ANALYSIS COMPLETE!")
print("="*40)
print(f"✓ Processed {total_customers:,} customers")
print(f"✓ Identified {len(unique_clusters)} distinct segments")
print(f"✓ Generated actionable marketing strategies")
print(f"✓ Best performing algorithm: {best_algorithm}")

# =============================================================================
# PART 14: INTERACTIVE DASHBOARD (BONUS)
# =============================================================================

print("\n" + "="*50)
print("PART 14: INTERACTIVE DASHBOARD")
print("="*50)

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import plotly.express as px

    # Create interactive dashboard
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Cluster Distribution', 'RFM 3D Scatter',
                       'Revenue by Segment', 'Customer Value Distribution'),
        specs=[[{'type': 'xy'}, {'type': 'scatter3d'}],
               [{'type': 'xy'}, {'type': 'xy'}]]
    )

    # 1. Cluster distribution pie chart
    cluster_counts = rfm_df['Cluster'].value_counts().sort_index()
    fig.add_trace(
        go.Pie(labels=[f'Cluster {c}' for c in cluster_counts.index],
               values=cluster_counts.values,
               name="Clusters"),
        row=1, col=1
    )

    # 2. 3D scatter plot
    fig.add_trace(
        go.Scatter3d(
            x=rfm_df['Recency'],
            y=rfm_df['Frequency'],
            z=rfm_df['Monetary'],
            mode='markers',
            marker=dict(
                size=3,
                color=rfm_df['Cluster'],
                colorscale='viridis',
                opacity=0.6
            ),
            text=[customer_segments[c]['name'] if c in customer_segments else f'Cluster {c}'
                  for c in rfm_df['Cluster']],
            name="Customers"
        ),
        row=1, col=2
    )

    # 3. Revenue by segment
    segment_revenues = [segment_values[c]['revenue'] for c in unique_clusters]
    segment_names = [customer_segments[c]['name'] for c in unique_clusters]

    fig.add_trace(
        go.Bar(x=segment_names, y=segment_revenues, name="Revenue"),
        row=2, col=1
    )

    # 4. Customer value distribution
    fig.add_trace(
        go.Histogram(x=rfm_df['Monetary'], nbinsx=30, name="Customer Value"),
        row=2, col=2
    )

    # Update layout
    fig.update_layout(
        title_text="Customer Segmentation Dashboard",
        height=800,
        showlegend=True
    )

    fig.show()

    # Additional interactive plots

    # RFM Correlation Matrix
    corr_matrix = rfm_df[['Recency', 'Frequency', 'Monetary']].corr()
    fig_corr = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu',
        text=corr_matrix.values.round(3),
        texttemplate="%{text}",
        textfont={"size":12}
    ))
    fig_corr.update_layout(title="RFM Correlation Matrix")
    fig_corr.show()

    print("✅ Interactive dashboard created successfully!")

except ImportError:
    print(⚠️  Plotly not available. Skipping interactive dashboard.")
except Exception as e:
    print(f"⚠️  Error creating interactive dashboard: {e}")

# =============================================================================
# FINAL SUMMARY AND NEXT STEPS
# =============================================================================

print("\n" + "🎯" + "="*60 + "🎯")
print("                    FINAL SUMMARY & NEXT STEPS")
print("🎯" + "="*60 + "🎯")

print(f"""
📊 ANALYSIS OVERVIEW:
   • Dataset: {total_customers:,} customers analyzed
   • Algorithm: {best_algorithm} (Silhouette Score: {max(kmeans_silhouette, dbscan_silhouette):.4f})
   • Segments: {len(unique_clusters)} distinct customer segments identified
   • Revenue: ${total_revenue:,.2f} total customer value

🎯 KEY SEGMENTS IDENTIFIED:
""")

for i, (cluster, segment) in enumerate(customer_segments.items(), 1):
    profile = segment['profile']
    print(f"   {i}. {segment['name']}: {profile['Size']} customers ({profile['Size_Percentage']:.1f}%)")

print(f"""
📈 NEXT STEPS:
   1. Implement targeted marketing campaigns for each segment
   2. Monitor segment migration over time
   3. A/B test different strategies within segments
   4. Calculate Customer Lifetime Value (CLV) for each segment
   5. Create automated triggers for customer segment changes
   6. Develop personalized product recommendations per segment

💡 ADVANCED ENHANCEMENTS:
   • Add demographic and behavioral data for deeper insights
   • Implement real-time segmentation updates
   • Create predictive models for customer churn
   • Develop cross-sell and upsell recommendation engines
   • Build automated marketing campaign triggers

🔄 REGULAR REVIEW:
   • Re-run analysis monthly/quarterly to track changes
   • Update marketing strategies based on segment performance
   • Monitor KPIs for each segment (conversion, retention, etc.)
""")

print("="*70)
print("          🎉 CUSTOMER SEGMENTATION ANALYSIS COMPLETE! 🎉")
print("="*70)