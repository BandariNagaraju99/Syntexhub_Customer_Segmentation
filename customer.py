#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# In[7]:


get_ipython().system('pip install openpyxl')


# In[8]:


df = pd.read_excel("Online Retail.xlsx")


# In[9]:


df.head()


# In[10]:


df.shape


# In[11]:


df.columns


# In[12]:


df.info()


# In[13]:


df.describe()


# In[14]:


df.isnull().sum()


# In[15]:


df = df.dropna(subset=['CustomerID'])


# In[16]:


df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]


# In[17]:


df = df[df['Quantity'] > 0]


# In[18]:


df = df[df['UnitPrice'] > 0]


# In[19]:


df.shape


# In[20]:


df['TotalAmount'] = df['Quantity'] * df['UnitPrice']


# In[21]:


customer_data = df.groupby('CustomerID').agg({
    'Quantity':'sum',
    'TotalAmount':'sum'
}).reset_index()


# In[22]:


customer_data.head()


# In[23]:


customer_data.columns = [
    'CustomerID',
    'TotalQuantity',
    'TotalSpending'
]


# In[24]:


X = customer_data[['TotalQuantity','TotalSpending']]


# In[25]:


scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# In[26]:


wcss = []

for i in range(1,11):
    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)


# In[27]:


plt.figure(figsize=(8,5))

plt.plot(range(1,11), wcss, marker='o')

plt.title("Elbow Method")

plt.xlabel("Number of Clusters")

plt.ylabel("WCSS")

plt.show()


# In[28]:


kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

customer_data['Cluster'] = kmeans.fit_predict(X_scaled)


# In[29]:


customer_data.head()


# In[30]:


plt.figure(figsize=(10,6))

plt.scatter(
    customer_data['TotalQuantity'],
    customer_data['TotalSpending'],
    c=customer_data['Cluster']
)

plt.xlabel("Total Quantity")

plt.ylabel("Total Spending")

plt.title("Customer Segments")

plt.show()


# In[31]:


cluster_profile = customer_data.groupby('Cluster').mean()

cluster_profile


# In[32]:


customer_data['Cluster'].value_counts()


# In[33]:


customer_data.to_csv(
    "Customer_Segments.csv",
    index=False
)


# In[34]:


for cluster in sorted(customer_data['Cluster'].unique()):

    segment = customer_data[
        customer_data['Cluster']==cluster
    ]

    print("="*50)

    print(f"Cluster {cluster}")

    print("Customers :", len(segment))

    print("Average Quantity :", round(segment['TotalQuantity'].mean(),2))

    print("Average Spending :", round(segment['TotalSpending'].mean(),2))


# In[35]:


# Get input from the user
quantity = float(input("Enter Total Quantity Purchased: "))
spending = float(input("Enter Total Spending: "))

# Create input data
new_customer = [[quantity, spending]]

# Scale the input using the same scaler
new_customer_scaled = scaler.transform(new_customer)

# Predict the cluster
cluster = kmeans.predict(new_customer_scaled)

print(f"\nThe customer belongs to Cluster: {cluster[0]}")


# In[ ]:




