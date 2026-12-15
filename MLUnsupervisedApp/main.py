import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


st.title('Unsupervised Machine Learning')
st.subheader('Building and evaluating models from beginning to end')

tab1, tab2, tab3, tab4 = st.tabs(['Selecting Dataset', 'Principal Component Analysis', 'K-Means Clustering', 'Hierarchical Clustering'])
app_dir = Path(__file__).parent

@st.cache_data
def load_clean_data(file_source):
    df = pd.read_csv(file_source)
    missing_count = df.isna().mean()
    columns_kept = missing_count[missing_count <= 0.5].index.to_list()
    columns_dropped = [c for c in df.columns if c not in columns_kept]
    df = df.drop(columns = columns_dropped)
    return df, columns_dropped

with tab1:
    st.header('1. Select Your Dataset', divider = 'gray')

    with st.container(border = True):
        st.caption('Use one of our provided dataset or upload your own CSV file to begin.')
        toggle = st.toggle('Upload my own dataset')
        if toggle:
            file = st.file_uploader('Upload your CSV file', type = 'csv', key = 'user_upload')
            file_name = 'Your Dataset'

        else:
            file_name = st.radio('Select an example dataset',['the Hit Shows on Netflix Dataset', 'the Titanic Dataset'])
            if file_name == 'the Titanic Dataset':
                file = app_dir / 'titanic_data copy.csv'
            else:
                file = app_dir /'streaming_show_hits.csv'
        if file is not None:
                st.markdown(f'#### You are building a model with {file_name}')

    if file is not None:
        dataframe, columns_dropped = load_clean_data(file)
        df_clean = dataframe.copy()

        st.header('2. Tidying the Dataset', divider = 'gray')
        with st.container(border = True):

            m1, m2, m3, m4 = st.columns(4)
            m1.metric('Total Rows', f'{len(df_clean):,}')
            m2.metric('Usable Columns', f'{len(df_clean.columns)}')
            m4.metric('Rows with null values', f'{df_clean.isna().any(axis=1).sum()}')
            m3.metric('Columns with null values', f'{df_clean.isna().any(axis=0).sum()}')

            if columns_dropped:
                st.caption(f"Excluded sparse columns (>50% missing): {', '.join(columns_dropped)}")

            with st.expander("Preview Raw Data"):
                st.dataframe(df_clean.head(), width = 'stretch')

            with st.container(border = True):
                st.markdown('#### Basic Statistical Summary')
                st.dataframe(df_clean.describe())
            numeric_cols = df_clean.select_dtypes(include='number').columns
            null_cols = df_clean.columns[df_clean.isna().any()].tolist()

            for col in null_cols:
                if col in numeric_cols:
                    options = [ 'Delete column', 'Delete rows','0','Mean', 'Median']
                else:
                    options = ['Delete column', 'Delete rows']
                
                tidy_method = st.selectbox(f'Choose a method to handle null values for {col}', options, key = f'tidy_{col}')
                if tidy_method == 'Median':
                    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
                elif tidy_method == '0':
                    df_clean[col] = df_clean[col].fillna(0)
                elif tidy_method == 'Mean':
                    df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
                elif tidy_method == 'Delete rows':
                    df_clean = df_clean.dropna(subset=[col])
                elif tidy_method == 'Delete column':
                    df_clean = df_clean.drop(columns = col)
                    if col in numeric_cols:
                        numeric_cols = numeric_cols.drop(col)

            with st.expander("Preview Tidy Data"):
                        st.dataframe(df_clean.head(), width = 'stretch')


        st.header('3. Preprocess Data', divider = 'gray')
        with st.container(border = True):
            st.write('For each of the machine learning models, categorical variables need to be encoded into numeric variables.')

            non_numeric_df = df_clean.select_dtypes(exclude='number')

            unique_vals_df = (
            df_clean[non_numeric_df.columns]
                .nunique()
                .reset_index()
                .rename(columns={"index": "Column", 0: "Unique Count"})
                )

            st.dataframe(unique_vals_df, hide_index=True)

            encoded = st.multiselect('Select which categorical variables you want to include', non_numeric_df.columns, key = 'encode')
            cols_to_keep = list(numeric_cols) + encoded
            df_model = df_clean[cols_to_keep].copy()

            mappings = {}
            for val in encoded:
                unique_categories = df_model[val].unique()
                mapi = {category: i for i, category in enumerate(unique_categories)}
                mappings[val] = mapi

                df_model[val]=df_model[val].map(mapi)

                st.markdown(f"Mapping for {val}: {mapi}")

        with st.container(border = True):
            st.subheader('Navigate to the Principal Component Analysis, K-Means Clustering, or Hierarchical Clustering tabs to build a model!')

with tab2:
    st.header('1. What Happens in PCA', divider = 'gray')
    with st.container(border = True):
        st.markdown('In principal component analysis, the featues of your dataset are reduced to fewer dimensions. For the baseline, include as many features as possible.')
        st.markdown(f"**Features included in PCA ({len(df_model.columns)}):**")
        final_cols = st.pills("Features",
                 options = df_model.columns.tolist(),
                 label_visibility = 'collapsed',
                 key = 'selected_cols_pca',
                 selection_mode = 'multi'
                 )
        scale = st.radio(r'Choose whether to scale your features with respect to $\mu$ and $\sigma$', ['Scaled (recommended)', 'Raw (unscaled)'],
                            horizontal = True,
                            key = 'pca_scale')
        st.session_state['scale'] = scale
        X1 = df_model[cols_to_keep].copy()

    st.header('2. Computing and Visualizing baseline PCA')
    with st.container(border = True):
        st.markdown('First we will build a 2 dimensional PCA model to develop a basic intuition.')
        st.markdown('Consider what is a potential "target" variable? What will this PCA model help you distinguish from your model?')
        target = st.selectbox('Select a "target" variable to create a PCA scatterplot. This will exclude that variable from both the scaling and computing data.',cols_to_keep, key = 'pca_2d_target')
        if final_cols:
            feature_cols = [c for c in final_cols if c != target]
        else:
            feature_cols = [c for c in cols_to_keep if c != target]

        if len(feature_cols) == 1 :
            st.warning('Select at least 2 features, excluding the "target" variable')
        else:
            pca = PCA(n_components=2)
            if scale =='Scaled (recommended)':
                scaler = StandardScaler()
                X = pd.DataFrame(scaler.fit_transform(X1), columns = X1.columns, index = X1.index)
            else:
                X = X1.copy()
            X_pca = pca.fit_transform(X[feature_cols])
            explained_variance = pca.explained_variance_ratio_

            c1, c2, c3 = st.columns(3)
            c1.metric('PC1 Variance', f'{explained_variance[0].sum():.3f}')
            c2.metric('PC2 Variance', f'{explained_variance[1].sum():.3f}')
            c3.metric('Total Variance Captured', f'{explained_variance.sum():.3f}')

            y = df_clean[target] # NOT encoded
            unique_targets = sorted(y.dropna().unique())
            fig, ax = plt.subplots(figsize = (8,6))

            cmap = plt.get_cmap('tab10')
            for idx, val in enumerate(unique_targets):
                mask = (y == val).values
                ax.scatter(
                    X_pca[mask, 0],
                    X_pca[mask, 1],
                    color = cmap(idx),
                    alpha = 0.7,
                    label = str(val),
                    edgecolor = 'k',
                    s = 60
                )
            ax.legend(title = target, loc = 'best')
            ax.set_xlabel(f"Principal Component 1 ({explained_variance[0]:.3f})")
            ax.set_ylabel(f"Principal Component 2 ({explained_variance[0]:.3f})")
            ax.set_title(f'PCA: 2D Projection Colored by {target}')
            st.pyplot(fig)
            plt.close(fig)

            loadings_df = pd.DataFrame(
                pca.components_,
                columns = feature_cols,
                index = [f'PC{i+1}' for i in range(pca.n_components_)]
            )

            features = loadings_df.columns.tolist()
            y_pos = np.arange(len(features))
            bar_height =  0.3

            fig, ax = plt.subplots(figsize=(10, 10))

            ax.barh(y_pos + bar_height/2,
                    loadings_df.loc['PC1'],
                    bar_height,
                    label='PC1', color='#1b2a4a', edgecolor='none')

            ax.barh(y_pos - bar_height/2,
                    loadings_df.loc['PC2'],
                    bar_height,
                    label='PC2', color='#c5a829', edgecolor='none')

            ax.set_yticks(y_pos)
            ax.set_yticklabels(features)
            ax.set_xlabel('Loading Weight')
            ax.set_title('PCA Loadings (how each stat contributes)', fontweight='bold', loc='left')
            ax.axvline(0, color='grey', linewidth=0.8)
            
            ax.legend(loc='upper right', frameon=True)
            ax.invert_yaxis()          
            ax.grid(axis='x', alpha=0.3)
            ax.set_frame_on(False)    
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
    st.header('3. Tuning the PCA Model', divider = 'gray')
    with st.container(border = True):
        st.markdown("Now, let's improve upon the above process. We can change which variables are including in the dimension reduction. Additionally, we can change the number of dimensions!")
        cols_tuned = st.pills("Select which columns seem the most distinct, based on the loadings plot",
                              options = feature_cols,
                              label_visibility = 'collapsed',
                              selection_mode = 'multi')
        active_tuned_cols = cols_tuned if cols_tuned else feature_cols


        if len(cols_tuned) !=0:
            active_cols = [c for c in cols_tuned if c != target]
        else:
            active_cols = [c for c in cols_to_keep if c != target]

        if len(active_cols) < 3 :
            st.warning('Select at least 3 features, excluding the "target" variable')
        else:
            number = st.slider('Number of PCA components:', min_value = 2, max_value = len(active_cols), value = 2, step = 1, key = 'pca_n_components')
            X_tune = X[active_cols]
            pca_full = PCA(n_components = number).fit(X_tune)
            X_pca_tuned = pca_full.fit_transform(X_tune)

            st.session_state['X_pca'] = X_pca_tuned
            st.session_state['pca_features'] = active_cols
            components = range(1, len(pca_full.explained_variance_ratio_) + 1)
            explained = pca_full.explained_variance_ratio_ * 100  # individual variance (%) per component
            cumulative = np.cumsum(explained)

            # Create the combined plot
            fig, ax1 = plt.subplots(figsize=(8, 6))

            # Bar plot for individual variance explained
            bar_color = 'steelblue'
            ax1.bar(components, explained, color=bar_color, alpha=0.8, label='Individual Variance')
            ax1.set_xlabel('Principal Component')
            ax1.set_ylabel('Individual Variance Explained (%)', color=bar_color)
            ax1.tick_params(axis='y', labelcolor=bar_color)
            ax1.set_xticks(components)
            ax1.set_xticklabels([f"PC{i}" for i in components])

            # Add percentage labels on each bar
            for i, v in enumerate(explained):
                ax1.text(components[i], v + 1, f"{v:.1f}%", ha='center', va='bottom', fontsize=10, color='black')

            # Create a second y-axis for cumulative variance explained
            ax2 = ax1.twinx()
            line_color = 'crimson'
            ax2.plot(components, cumulative, color=line_color, marker='o', label='Cumulative Variance')
            ax2.set_ylabel('Cumulative Variance Explained (%)', color=line_color)
            ax2.tick_params(axis='y', labelcolor=line_color)
            ax1.set_ylim(0,100)
            ax2.set_ylim(0, 100)

            # Remove grid lines
            ax1.grid(False)
            ax2.grid(False)

            # Combine legends from both axes and position the legend inside the plot (middle right)
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right', bbox_to_anchor=(0.85, 0.5))

            plt.title('PCA: Variance Explained', pad=20)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
with tab3:
    st.header('1. What happens in K-Means Clustering', divider = 'gray')
    with st.container(border = True):
        st.markdown('In K-Means clustering, a distance metric is used to create clusters around k centroids. You can then classify the data into k groups based on the clusters, using domain knowledge to infer what the clusters might mean. This allows you to discover hidden or latent structures in unlabeled data. ')
        st.markdown('We will visualize the K-Means Clustering model using the tuned PCA model from tab2. Thus, the features will scale if you selected that previously, and remain raw if that was how the PCA model was trained. ')    
        kmeans_features = st.session_state['pca_features']
        kmeans_scale = st.session_state['scale']
        X_kmeans = st.session_state['X_pca']

        st.info(f"Running K-Means on {kmeans_scale} data across {X_kmeans.shape[1]} PCA components using: {', '.join(kmeans_features)}")

    st.header('2. Selecting the Best K-Value', divider = 'gray')
    with st.container(border = True):
        ks = range(2, 11)
        wcss = []              
        silhouette_scores = []
        for k in ks:
            km = KMeans(n_clusters=k, random_state=42)
            km.fit(X_kmeans)
            wcss.append(km.inertia_)  # inertia: sum of squared distances within clusters
            labels = km.labels_
            silhouette_scores.append(silhouette_score(X_kmeans, labels))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize = (12,5))

        ax1.plot(ks, wcss, marker = 'o')
        ax1.set_xlabel('Number of Clusters (k)')
        ax1.set_ylabel('Within-Cluster Sum of Squares (WCSS)')
        ax1.set_title('Elbow Plot for Optimal k')

        ax2.plot(ks, silhouette_scores, marker = 'o')
        ax2.set_xlabel('Number of Clusters (k)')
        ax2.set_ylabel('Silhouette Score')
        ax2.set_title('Silhouette Score for Optimal k')

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        k_centroid = st.number_input('Number of Centroids (k)', min_value = 2, max_value = 15, value = 3, step = 1)
        kmeans = KMeans(n_clusters = k_centroid)
        clusters = kmeans.fit_predict(X_kmeans)

    st.header('3. Visualizing K-Means Clustering with PCA')
    with st.container(border = True):
        st.markdown('To observe the K-Means Clustering model in a tangible way, we can view the data with respect to principal components.')
        fig, ax1 = plt.subplots(figsize=(8, 6))
        for cluster_label in np.unique(clusters):
            indices = np.where(clusters == cluster_label)

            ax1.scatter(
                X_kmeans[indices, 0],
                X_kmeans[indices, 1],
                alpha = 0.6,
                edgecolor = 'black',
                s = 60,
                label = f'Cluster {cluster_label}'
            )
        ax1.set_xlabel('Principal Component 1')
        ax1.set_ylabel('Principal Component 2')
        ax1.set_title(f'K-Means Clusters (k={k_centroid}) Projected onto PC1 vs PC2')
        ax1.legend(title = 'Cluster', loc = 'best')
        st.pyplot(fig)
        plt.close(fig)