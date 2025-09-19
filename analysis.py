# Step 1: Import necessary libraries
import pandas as pd

# Step 2: Load metadata.csv into a DataFrame
try:
    df = pd.read_csv('metadata.csv')
except FileNotFoundError:
    print("Error: metadata.csv not found. Please ensure the file is in the correct directory.")
    exit() # Exit if the critical file is not found
except Exception as e:
    print(f"An unexpected error occurred while loading metadata.csv: {e}")
    exit() # Exit for other loading errors

# --- Data Inspection and Preprocessing ---

print("\n--- Initial Data Inspection ---")

# Step 3: Inspect the first 5 rows of the DataFrame
print("\nFirst 5 rows of the DataFrame:")
print(df.head())

# Step 4: Check DataFrame dimensions
print(f"\nDataFrame dimensions (rows, columns): {df.shape}")

# Step 5: Check data types and structures
print("\nDataFrame data types:")
print(df.dtypes)

# Step 6: Check for missing values
print("\nMissing values in each column (top 15):")
# Using .head(15) to limit output for brevity, can be removed to see all
print(df.isnull().sum().sort_values(ascending=False).head(15))

# Step 7: Basic statistics for numerical columns
print("\nBasic statistics for numerical columns:")
print(df.describe())

print("\n--- Data Cleaning and Feature Engineering ---")

# Step 1: Identify columns with many missing values
missing_ratio = df.isnull().mean().sort_values(ascending=False)
print("\nColumns with highest missing ratio:")
print(missing_ratio.head(10))

# Step 2: Drop rows missing publish_time or title (critical columns for analysis)
df = df.dropna(subset=['publish_time', 'title'])

# Step 3: Convert date columns to datetime, coercing errors to NaT
df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')

# Drop rows where publish_time conversion failed
df = df.dropna(subset=['publish_time'])

# Step 4: Extract year, month, day from publish_time column
df['year'] = df['publish_time'].dt.year
df['month'] = df['publish_time'].dt.month
df['day'] = df['publish_time'].dt.day

# Step 5: Create abstract word count column
# Ensure 'abstract' column exists and handle potential NaNs gracefully
if 'abstract' in df.columns:
    df['abstract_word_count'] = df['abstract'].apply(lambda x: len(str(x).split()))
else:
    print("\nWarning: 'abstract' column not found. Skipping abstract word count calculation.")
    df['abstract_word_count'] = 0 # Default to 0 or handle as appropriate

print("\nCleaned dataset sample:")
print(df.head())



# --- Analysis and Visualization ---
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

print("\n--- Data Analysis and Visualization ---")

# Check if DataFrame is empty before proceeding with visualizations
if df.empty:
    print("DataFrame is empty after cleaning. Skipping visualizations.")
else:
    # Step 1: Count papers by year
    papers_per_year = df['year'].value_counts().sort_index()
    print("\nPapers published per year:")
    print(papers_per_year)

    plt.figure(figsize=(10, 6)) # Increased figure size for better readability
    papers_per_year.plot(kind='bar', color='skyblue')
    plt.title("Publications by Year")
    plt.xlabel("Year")
    plt.ylabel("Number of Papers")
    plt.xticks(rotation=45, ha='right') # Rotate x-axis labels for better fit
    plt.tight_layout() # Adjust layout to prevent labels from overlapping
    plt.show()

    # Step 2: Top journals publishing COVID-19 research
    top_journals = df['journal'].value_counts().head(10)
    print("\nTop 10 journals publishing COVID-19 research:")
    print(top_journals)

    plt.figure(figsize=(12, 7)) # Increased figure size
    top_journals.plot(kind='bar', color='lightgreen')
    plt.title("Top 10 Journals Publishing COVID-19 Research")
    plt.xlabel("Journal")
    plt.ylabel("Number of Papers")
    plt.xticks(rotation=60, ha='right') # More rotation for journal names
    plt.tight_layout()
    plt.show()

    # Step 3: Word cloud of common words in titles
    # Ensure 'title' column exists and handle potential NaNs
    if 'title' in df.columns and not df['title'].dropna().empty:
        all_titles = ' '.join(df['title'].dropna().astype(str))
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate(all_titles)
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title("Common Words in Paper Titles")
        plt.show()
    else:
        print("\nWarning: 'title' column is empty or not found. Skipping Word Cloud generation.")

    # Step 4: Distribution of abstract word counts
    # Ensure 'abstract_word_count' column exists and is not all zeros
    if 'abstract_word_count' in df.columns and df['abstract_word_count'].sum() > 0:
        plt.figure(figsize=(10, 6))
        sns.histplot(df['abstract_word_count'], bins=30, kde=True, color='salmon')
        plt.title("Distribution of Abstract Word Counts")
        plt.xlabel("Word Count")
        plt.ylabel("Number of Papers")
        plt.tight_layout()
        plt.show()
    else:
        print("\nWarning: 'abstract_word_count' column is empty or contains only zeros. Skipping histogram.")


# --- Streamlit App ---
import streamlit as st

st.title("CORD-19 Data Explorer")
st.write("Simple exploration of COVID-19 research papers")

if df.empty:
    st.warning("No data available to display. Please check the `metadata.csv` file and data preprocessing steps.")
else:
    # Year range selector
    # Ensure min/max year are valid integers
    try:
        year_min = int(df['year'].min())
        year_max = int(df['year'].max())
        if year_min == year_max: # Handle case where only one year is present
            year_range = st.slider("Select year", year_min, year_max, year_min)
            filtered = df[df['year'] == year_range]
        else:
            year_range = st.slider("Select year range", year_min, year_max, (year_min, year_max))
            filtered = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]
    except ValueError:
        st.error("Could not determine valid year range for filtering.")
        filtered = pd.DataFrame() # Empty DataFrame if years are problematic

    if filtered.empty:
        st.warning("No data matches the selected year range.")
    else:
        st.write("### Sample Data")
        st.dataframe(filtered.head())

        st.write("### Publications by Year")
        year_counts = filtered['year'].value_counts().sort_index()
        if not year_counts.empty:
            st.bar_chart(year_counts)
        else:
            st.info("No publications found for the selected year range.")

        st.write("### Top Journals")
        top_journals_st = filtered['journal'].value_counts().head(10)
        if not top_journals_st.empty:
            st.bar_chart(top_journals_st)
        else:
            st.info("No journal data found for the selected year range.")
