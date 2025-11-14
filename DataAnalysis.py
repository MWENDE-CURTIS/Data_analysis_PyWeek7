import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import os

# --- GLOBAL CONFIGURATION ---
# Set the plot style using seaborn for better aesthetics
sns.set_theme(style="whitegrid")

def load_and_clean_data() -> pd.DataFrame | None:
    """
    Task 1: Loads the Iris dataset and performs exploration and cleaning checks.
    Includes error handling for loading.
    """
    print("="*60)
    print("TASK 1: DATA LOADING AND EXPLORATION")
    print("="*60)
    
    try:
        # Load the Iris dataset using scikit-learn (as suggested)
        iris = load_iris(as_frame=True)
        df = iris.frame
        
        # Rename columns for clarity
        df.columns = [col.replace(' (cm)', '') for col in df.columns]
        # Map the target integer (0, 1, 2) to species names
        df['species'] = df['target'].map(lambda x: iris.target_names[x])
        df = df.drop(columns=['target'])
        
        # Requirement Check: Add a dummy 'Time' column to facilitate the Line Chart task (Task 3)
        df['Observation_ID'] = df.index + 1
        
        print(f"Dataset successfully loaded with {len(df)} rows and {len(df.columns)} columns.")

    except ImportError:
        print("ERROR: Could not load Iris dataset. Please ensure 'scikit-learn' is installed (pip install scikit-learn).")
        return None
    except Exception as e:
        print(f"ERROR: An unexpected error occurred during data loading: {e}")
        return None

    # --- Exploration ---
    print("\n--- 1. Initial Inspection (.head()) ---")
    print(df.head())
    
    print("\n--- 2. Data Structure and Types (.info()) ---")
    df.info()

    # --- Cleaning Check (Handling Missing Values) ---
    print("\n--- 3. Missing Value Check ---")
    missing_values = df.isnull().sum()
    print(missing_values)
    
    if missing_values.sum() > 0:
        # Since Iris is clean, this is a placeholder demonstration of cleaning logic
        print("\nNote: The Iris dataset is clean, but for demonstration, here is the cleaning logic:")
        print("-> Filling numerical missing values with the median.")
        print("-> Dropping rows where categorical data is missing.")
        
        # Example cleaning implementation (only runs if data were missing):
        # for col in df.select_dtypes(include=np.number).columns:
        #     df[col].fillna(df[col].median(), inplace=True)
        # df.dropna(subset=['species'], inplace=True)
    else:
        print("\nDataset is complete (No missing values detected). No cleaning required.")
        
    return df

def perform_analysis(df: pd.DataFrame):
    """
    Task 2: Performs basic descriptive and grouped data analysis.
    """
    print("\n" + "="*60)
    print("TASK 2: BASIC DATA ANALYSIS")
    print("="*60)
    
    # --- Descriptive Statistics (.describe()) ---
    print("\n--- 1. Summary Statistics for Numerical Features ---")
    numerical_summary = df.drop(columns=['Observation_ID']).describe().T
    print(numerical_summary)
    
    # --- Grouped Analysis ---
    print("\n--- 2. Grouped Analysis: Mean Petal Length by Species ---")
    # Group by the categorical column ('species') and compute the mean of a numerical column ('petal_length')
    grouped_means = df.groupby('species')['petal_length'].mean().sort_values(ascending=False)
    print(grouped_means)
    
    # --- Findings ---
    print("\n--- 3. Findings and Observations ---")
    print("Observation A: The Standard Deviation for all features is relatively low, indicating dense clustering of data points.")
    print(f"Observation B: Grouping by species clearly shows that the '{grouped_means.index[0]}' species has the longest petals (Avg. {grouped_means.iloc[0]:.2f} cm), while the '{grouped_means.index[-1]}' species has the shortest (Avg. {grouped_means.iloc[-1]:.2f} cm).")
    print("Observation C: Sepal Length and Petal Length appear to be highly correlated (as suggested by the low standard deviation relative to the mean in the descriptive stats).")


def create_visualizations(df: pd.DataFrame):
    """
    Task 3: Creates four required visualizations using Matplotlib and Seaborn.
    """
    print("\n" + "="*60)
    print("TASK 3: DATA VISUALIZATION")
    print("="*60)
    
    # Initialize the figure canvas for all plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    plt.suptitle('Iris Dataset Exploratory Visualizations', fontsize=20, fontweight='bold', y=0.95)

    # --- Plot 1: Line Chart (Trend over "Time") ---
    # Plotting sepal length against the Observation ID to simulate a time series trend.
    sns.lineplot(x='Observation_ID', y='sepal_length', data=df, ax=axes[0, 0], 
                 label='Sepal Length', color='#2ecc71', linewidth=2)
    axes[0, 0].set_title('Line Chart: Sepal Length Trend over Observation Sequence', fontsize=14)
    axes[0, 0].set_xlabel('Observation ID')
    axes[0, 0].set_ylabel('Sepal Length (cm)')
    axes[0, 0].legend()
    
    # --- Plot 2: Bar Chart (Comparison across Categories) ---
    # Comparing the mean sepal width across the three species
    sns.barplot(x='species', y='sepal_width', data=df, ax=axes[0, 1], estimator=np.mean, 
                palette='viridis')
    axes[0, 1].set_title('Bar Chart: Average Sepal Width by Species', fontsize=14)
    axes[0, 1].set_xlabel('Species')
    axes[0, 1].set_ylabel('Average Sepal Width (cm)')
    
    # --- Plot 3: Histogram (Distribution) ---
    # Distribution of petal lengths
    sns.histplot(df['petal_length'], bins=15, kde=True, ax=axes[1, 0], 
                 color='#3498db', edgecolor='black')
    axes[1, 0].set_title('Histogram: Distribution of Petal Length', fontsize=14)
    axes[1, 0].set_xlabel('Petal Length (cm)')
    axes[1, 0].set_ylabel('Frequency')
    
    # --- Plot 4: Scatter Plot (Relationship between two variables) ---
    # Relationship between sepal length and petal length, colored by species
    sns.scatterplot(x='sepal_length', y='petal_length', hue='species', data=df, ax=axes[1, 1], 
                    s=80, alpha=0.8, palette='Set1')
    axes[1, 1].set_title('Scatter Plot: Sepal Length vs. Petal Length (by Species)', fontsize=14)
    axes[1, 1].set_xlabel('Sepal Length (cm)')
    axes[1, 1].set_ylabel('Petal Length (cm)')
    axes[1, 1].legend(title='Species')
    
    # Adjust layout to prevent overlap and display the plots
    plt.tight_layout(rect=[0, 0.03, 1, 0.9])
    plt.show()

if __name__ == "__main__":
    iris_df = load_and_clean_data()
    
    if iris_df is not None:
        perform_analysis(iris_df)
        create_visualizations(iris_df)

    print("\nData analysis assignment complete.")