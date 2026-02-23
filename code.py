"""
Genetic Analysis Pipeline
- Reads genotype-trait data
- Calculates genetic distance between genotypes
- Performs PCA analysis
- Generates hierarchical clustering with dendrogram
- Creates visualizations and exports all results to xlsx
"""

# ===============================
# 1. Import Libraries
# ===============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform, pdist
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("GENETIC ANALYSIS PIPELINE")
print("=" * 60)

# ===============================
# 2. Load and Prepare Data
# ===============================
print("\n[1] Loading data...")
file_path = "Data.csv"
df = pd.read_csv(file_path, index_col=0)

print(f"   - Traits: {df.shape[0]}")
print(f"   - Genotypes: {df.shape[1]}")
print(f"   - Data shape: {df.shape}")

# Transpose so genotypes are rows and traits are columns
genotype_data = df.T  # rows = genotypes, columns = traits
print(f"   - Transposed shape: {genotype_data.shape}")

# ===============================
# 3. Standardize Data
# ===============================
print("\n[2] Standardizing data...")
scaler = StandardScaler()
scaled_data = scaler.fit_transform(genotype_data)
scaled_df = pd.DataFrame(scaled_data, index=genotype_data.index, columns=genotype_data.columns)

# ===============================
# 4. Calculate Genetic Distance Matrix
# ===============================
print("\n[3] Calculating genetic distance matrix...")
distance_matrix = pairwise_distances(scaled_data, metric="euclidean")
distance_df = pd.DataFrame(distance_matrix, index=genotype_data.index, columns=genotype_data.index)

print(f"   - Distance matrix shape: {distance_df.shape}")
print(f"   - Mean distance: {distance_matrix[np.triu_indices_from(distance_matrix, k=1)].mean():.4f}")
print(f"   - Max distance: {distance_matrix.max():.4f}")

# ===============================
# 5. PCA Analysis
# ===============================
print("\n[4] Performing PCA analysis...")
pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled_data)

pca_df = pd.DataFrame({
    "PC1": pca_result[:, 0],
    "PC2": pca_result[:, 1],
    "Genotype": genotype_data.index
})

explained_var_pc1 = pca.explained_variance_ratio_[0] * 100
explained_var_pc2 = pca.explained_variance_ratio_[1] * 100
total_var = explained_var_pc1 + explained_var_pc2

print(f"   - PC1 variance: {explained_var_pc1:.2f}%")
print(f"   - PC2 variance: {explained_var_pc2:.2f}%")
print(f"   - Total variance: {total_var:.2f}%")

# ===============================
# 6. K-Means Clustering
# ===============================
print("\n[5] Performing K-means clustering...")
k = 3  # Adjust based on dataset
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
kmeans_clusters = kmeans.fit_predict(scaled_data) + 1  # Clusters start from 1
pca_df["KMeans_Cluster"] = kmeans_clusters

print(f"   - Number of clusters: {k}")
for i in range(1, k + 1):
    count = (kmeans_clusters == i).sum()
    print(f"   - Cluster {i}: {count} genotypes")

# ===============================
# 7. Hierarchical Clustering (Dendrogram)
# ===============================
print("\n[6] Performing hierarchical clustering...")
# Use pdist on the scaled data for linkage
condensed_dist = pdist(scaled_data, metric='euclidean')
Z = linkage(condensed_dist, method='average')

# Cut dendrogram to create clusters
distance_threshold = np.percentile(Z[:, 2], 70)  # 70th percentile
dendro_clusters = fcluster(Z, distance_threshold, criterion='distance')

print(f"   - Distance threshold: {distance_threshold:.4f}")
print(f"   - Number of dendrogram groups: {len(np.unique(dendro_clusters))}")

for group_num in np.unique(dendro_clusters):
    count = (dendro_clusters == group_num).sum()
    print(f"   - Dendrogram Group {group_num}: {count} genotypes")

# ===============================
# 8. Create Genetic Distance Heatmap with Dendrogram
# ===============================
print("\n[7] Creating genetic distance heatmap with dendrogram...")

# Create color mapping for dendrogram clusters
unique_dendro = np.unique(dendro_clusters)
n_dendro_clusters = len(unique_dendro)
colors = plt.cm.hsv(np.linspace(0, 0.95, n_dendro_clusters))
cluster_colors = {cluster: colors[i] for i, cluster in enumerate(unique_dendro)}

# Create color labels
row_colors = [cluster_colors[dendro_clusters[list(genotype_data.index).index(genotype)]]
              for genotype in distance_df.index]
col_colors = row_colors

# Create clustermap (full matrix, both upper and lower triangle)
fig = plt.figure(figsize=(16, 14))
g = sns.clustermap(
    distance_df,
    cmap="YlOrRd",
    figsize=(16, 14),
    method="average",
    row_cluster=True,
    col_cluster=True,
    xticklabels=True,
    yticklabels=True,
    row_colors=row_colors,
    col_colors=col_colors,
    cbar_kws={"label": "Genetic Distance (Euclidean)"}
)

plt.suptitle(f"Genetic Distance Heatmap with Dendrogram ({n_dendro_clusters} Groups)",
             fontsize=16, fontweight='bold', y=0.98)

# Add legend for cluster colors
handles = [mpatches.Patch(facecolor=cluster_colors[cluster], label=f'Group {cluster}')
          for cluster in sorted(unique_dendro)]
g.ax_heatmap.legend(handles=handles, bbox_to_anchor=(1.3, 1), loc='upper left',
                   ncol=1, fontsize=9, title='Dendrogram Groups', title_fontsize=10)

plt.tight_layout()
plt.savefig("01_genetic_distance_heatmap_dendrogram.png",
            dpi=300, bbox_inches='tight')
print("   ✓ Saved: 01_genetic_distance_heatmap_dendrogram.png")
plt.close()

# ===============================
# 9. Create PCA Plot (Simple Version - K-means Clusters, No Legend)
# ===============================
print("\n[8] Creating PCA plot...")

plt.figure(figsize=(12, 9))
scatter = plt.scatter(pca_df["PC1"], pca_df["PC2"],
                     c=pca_df["KMeans_Cluster"],
                     cmap="Set3", s=200, alpha=0.7, edgecolors='black', linewidth=1.5)

# Add genotype labels
for idx, row in pca_df.iterrows():
    plt.annotate(row['Genotype'],
                (row['PC1'], row['PC2']),
                xytext=(5, 5), textcoords='offset points',
                fontsize=8, alpha=0.8)

plt.xlabel(f"PC1 ({explained_var_pc1:.2f}% variance)", fontsize=12, fontweight='bold')
plt.ylabel(f"PC2 ({explained_var_pc2:.2f}% variance)", fontsize=12, fontweight='bold')
plt.title("PCA of Genotypes", fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("02_PCA_plot.png", dpi=300, bbox_inches='tight')
print("   ✓ Saved: 02_PCA_plot.png")
plt.close()

# ===============================
# 10. Export Results to XLSX Files
# ===============================
print("\n[9] Exporting results to Excel files...")

# 10a. Genetic Distance Matrix
print("   - Exporting genetic distance matrix...")
distance_df.to_excel("03_genetic_distance_matrix.xlsx")
print("   ✓ Saved: 03_genetic_distance_matrix.xlsx")

# 10b. K-means Clustering Results
print("   - Exporting K-means clustering results...")
kmeans_df = pd.DataFrame({
    "Genotype": genotype_data.index,
    "KMeans_Cluster": kmeans_clusters,
    "PC1": pca_df["PC1"].values,
    "PC2": pca_df["PC2"].values
})
kmeans_df.to_excel("04_kmeans_clustering_results.xlsx", index=False)
print("   ✓ Saved: 04_kmeans_clustering_results.xlsx")

# 10c. K-means Genotypes by Cluster (one column per cluster)
print("   - Exporting K-means genotypes by cluster...")
kmeans_by_cluster = {}
for cluster_num in sorted(np.unique(kmeans_clusters)):
    genotypes_in_cluster = genotype_data.index[kmeans_clusters == cluster_num].tolist()
    kmeans_by_cluster[f"KMeans_Cluster_{cluster_num}"] = genotypes_in_cluster

max_genotypes = max(len(v) for v in kmeans_by_cluster.values())
kmeans_padded = {}
for col, genotypes in kmeans_by_cluster.items():
    kmeans_padded[col] = genotypes + [""] * (max_genotypes - len(genotypes))

kmeans_grouped_df = pd.DataFrame(kmeans_padded)
kmeans_grouped_df.to_excel("05_kmeans_genotypes_by_cluster.xlsx", index=False)
print("   ✓ Saved: 05_kmeans_genotypes_by_cluster.xlsx")

# 10d. Dendrogram Clustering Results
print("   - Exporting dendrogram clustering results...")
dendro_result_df = pd.DataFrame({
    "Genotype": genotype_data.index,
    "Dendrogram_Group": dendro_clusters
})
dendro_result_df.to_excel("06_dendrogram_clustering_results.xlsx", index=False)
print("   ✓ Saved: 06_dendrogram_clustering_results.xlsx")

# 10e. Dendrogram Genotypes by Group (one column per group)
print("   - Exporting dendrogram genotypes by group...")
dendro_by_group = {}
for group_num in sorted(np.unique(dendro_clusters)):
    genotypes_in_group = genotype_data.index[dendro_clusters == group_num].tolist()
    dendro_by_group[f"Dendrogram_Group_{group_num}"] = genotypes_in_group

max_genotypes_dendro = max(len(v) for v in dendro_by_group.values())
dendro_padded = {}
for col, genotypes in dendro_by_group.items():
    dendro_padded[col] = genotypes + [""] * (max_genotypes_dendro - len(genotypes))

dendro_grouped_df = pd.DataFrame(dendro_padded)
dendro_grouped_df.to_excel("07_dendrogram_genotypes_by_group.xlsx", index=False)
print("   ✓ Saved: 07_dendrogram_genotypes_by_group.xlsx")

# 10f. PCA Results
print("   - Exporting PCA results...")
pca_df.to_excel("08_PCA_results.xlsx", index=False)
print("   ✓ Saved: 08_PCA_results.xlsx")

# ===============================
# 11. Summary Report
# ===============================
print("\n" + "=" * 60)
print("ANALYSIS COMPLETE - SUMMARY REPORT")
print("=" * 60)

print("\n📊 DATASET INFORMATION:")
print(f"   - Total Genotypes: {genotype_data.shape[0]}")
print(f"   - Total Traits: {genotype_data.shape[1]}")

print("\n🔬 PCA ANALYSIS:")
print(f"   - PC1 explains: {explained_var_pc1:.2f}% of variance")
print(f"   - PC2 explains: {explained_var_pc2:.2f}% of variance")
print(f"   - Total variance captured: {total_var:.2f}%")

print("\n🎯 K-MEANS CLUSTERING (K={})".format(k))
for i in range(1, k + 1):
    genotypes = genotype_data.index[kmeans_clusters == i].tolist()
    print(f"   - Cluster {i}: {len(genotypes)} genotypes")
    print(f"     {', '.join(genotypes[:5])}" + ("..." if len(genotypes) > 5 else ""))

print("\n🌳 DENDROGRAM CLUSTERING:")
for group_num in sorted(np.unique(dendro_clusters)):
    genotypes = genotype_data.index[dendro_clusters == group_num].tolist()
    print(f"   - Group {group_num}: {len(genotypes)} genotypes")
    print(f"     {', '.join(genotypes[:5])}" + ("..." if len(genotypes) > 5 else ""))

print("\n📁 EXPORTED FILES:")
print("   ✓ 01_genetic_distance_heatmap_dendrogram.png")
print("   ✓ 02_PCA_plot.png")
print("   ✓ 03_genetic_distance_matrix.xlsx")
print("   ✓ 04_kmeans_clustering_results.xlsx")
print("   ✓ 05_kmeans_genotypes_by_cluster.xlsx")
print("   ✓ 06_dendrogram_clustering_results.xlsx")
print("   ✓ 07_dendrogram_genotypes_by_group.xlsx")
print("   ✓ 08_PCA_results.xlsx")

print("\n" + "=" * 60)
print("All outputs have been generated successfully!")
print("=" * 60)
