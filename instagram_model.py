import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import streamlit as st

st.title("Instagram Post Engagement Analyzer")

file_upload = st.file_uploader("Upload the csv file: ", type=['csv'])

if file_upload is not None:
    data = pd.read_csv(file_upload, encoding='latin1')
    data = data.drop(columns=['From Home','From Hashtags','From Explore','From Other','Caption','Hashtags']).copy()
    data['Engagement'] = (data['Saves'] + data['Shares'] + data['Comments'] + data['Likes'] + data['Profile Visits'] + data['Follows']) / data['Impressions']

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)
    algorithm = KMeans(n_clusters=3, random_state=42)
    data['Clusters'] = algorithm.fit_predict(scaled_data)
    
    def eng(avg):
        if avg > 0.08:
            return 0
        elif avg > 0.05:
            return 1
        else:
            return 2
    data['Clusters'] = data['Engagement'].apply(eng)
    cluster_map = {0: 'Viral Content', 1: 'Moderate engaging Content', 2: 'Low performing Content'}
    data['ClusterNames'] = data['Clusters'].map(cluster_map)
    data['Engagement_rate'] = (data['Engagement']*100).round(1).astype(str) + '%'

    total_posts = len(data)
    cluster_count = data['ClusterNames'].value_counts()
    check_percentage = ((cluster_count / total_posts) * 100).round(2)

    st.subheader("Summary")
    summary = pd.DataFrame({
        'Group': cluster_count.index,
        'Number of Posts': cluster_count.values,
        'Percentage (%)': check_percentage.values
    })
    st.dataframe(summary)
    st.subheader("Analyzing Chart")
    fig, ax = plt.subplots(figsize=(8,6))
    chart_type=st.selectbox("Select the chart: ", options=[' ','Bar Chart','pie Chart'],index=0)
    if chart_type:
        if chart_type=='pie Chart':
            ax.pie(check_percentage.values, labels=cluster_count.index, autopct="%1.1f%%", colors=['green','yellow','red'], startangle=90)
            ax.set_title("Instagram Post Clusters by Engagement")
            st.pyplot(fig)
        elif chart_type=='Bar Chart':
            ax.bar(cluster_count.index, check_percentage.values, color=['green','yellow','red'])
            ax.set_xlabel("Groups")
            ax.set_ylabel("Quantity in percentage")
            ax.set_title("Instagram Post Clusters by Engagement")
            st.pyplot(fig)
    