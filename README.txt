# Smart Library Data Mining System (Easy Level)

## Project kya karta hai?
Library borrowing records ko analyze karta hai, popular books/categories dikhata hai,
students ki borrowing activity ko K-Means se groups mein divide karta hai, aur Apriori
association rules se related books suggest karta hai.

## Requirements
- Python 3.10 or newer recommended
- Windows / macOS / Linux

## Run on Windows
1. ZIP extract karein.
2. Project folder mein Command Prompt open karein.
3. Commands:
   ```bash
   python -m venv venv
   venv\\Scripts\\activate
   pip install -r requirements.txt
   streamlit run app.py
   ```
4. Browser mein local Streamlit dashboard khul jayega.

## Run on macOS/Linux
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Project modules
- Dashboard: overview metrics and charts
- Book Analysis: popular books, categories, ratings
- Student Clustering: K-Means segmentation
- Book Recommendations: Apriori association rules
- Dataset: view and download CSV

## Dataset
`data/library_data.csv` is a synthetic demonstration dataset (500 transactions, 100 anonymized
student IDs, 16 book titles). It is not real library/student data.

## Algorithms
- K-Means Clustering: groups students based on borrowing activity and related features.
- Apriori: finds book itemsets that frequently occur together in the same transaction.
- StandardScaler: scales numerical features before K-Means.

## Important limitation
This is a Data Mining analysis prototype, not a full library management system. It does not
include real login, book checkout/return operations, fines, or a production database.
