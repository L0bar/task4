import pandas as pd
import yaml
from collections import defaultdict
import matplotlib.pyplot as plt
DATASETS = ["DATA1", "DATA2", "DATA3"]
BASE_PATH = "data"

for folder in DATASETS:
    print(f"\n\n\n{folder}")

    users = pd.read_csv(f"{BASE_PATH}/{folder}/users.csv")
    orders = pd.read_parquet(f"{BASE_PATH}/{folder}/orders.parquet")
    with open(f"{BASE_PATH}/{folder}/books.yaml", "r") as f:
        books = pd.DataFrame(yaml.safe_load(f))

    # normalize column names
    orders.columns = orders.columns.str.lower()
    books.columns = books.columns.str.replace(":", "")
    users.columns = users.columns.str.lower()

    # remove duplicates
    orders = orders.drop_duplicates()
    users = users.drop_duplicates()
    books = books.drop_duplicates()

    # drop rows with missing critical fields
    orders = orders.dropna(subset=["timestamp", "quantity", "unit_price"])
    books = books.dropna(subset=["author"])

    # normalize email casing and fill missing values
    users["email"] = users["email"].str.lower()
    users = users.fillna("")

    # normalize timestamp format variations
    orders["timestamp"] = orders["timestamp"].str.replace("A.M.", "AM", regex=False)
    orders["timestamp"] = orders["timestamp"].str.replace("P.M",  "PM", regex=False)
    orders["timestamp"] = orders["timestamp"].str.replace(";", " ")
    orders["timestamp"] = orders["timestamp"].str.replace(",", " ")
    orders["timestamp"] = orders["timestamp"].str.strip()
    orders["timestamp"] = pd.to_datetime(orders["timestamp"], errors="coerce", format="mixed")
    orders["date"] = orders["timestamp"].dt.date

    # parse unit_price: handle euro sign and cent notation, convert EUR to USD (x1.2)
    orders["unit_price"] = orders["unit_price"].astype(str)
    is_euro = orders["unit_price"].str.contains("€")
    orders["unit_price"] = (
        orders["unit_price"]
        .str.replace("¢", ".", regex=False)   # convert cent notation: 22¢75 -> 22.75
        .str.extract(r"([\d\.]+)")[0]          # extract numeric value
        .astype(float)
    )
    orders.loc[is_euro, "unit_price"] *= 1.2   # EUR -> USD
    orders["paid_price"] = orders["quantity"] * orders["unit_price"]

    # task1 — top 5 days by revenue
    daily_revenue = orders.groupby("date")["paid_price"].sum()
    top5_days = daily_revenue.sort_values(ascending=False).head(5)

    # task2 — number of unique users
    df = orders.merge(users, left_on="user_id", right_on="id", how="left")
    for col in ["name", "email", "phone", "address"]:
        df[col] = df[col].astype(str).str.lower().str.strip()
    unique_users = df["user_id"].nunique()

    # task3 — number of unique author sets
    books["author_set"] = books["author"].apply(
        lambda x: tuple(sorted([a.strip() for a in x.split(",")]))
    )
    unique_author_sets = books["author_set"].nunique()

    # task4 — most popular author by total books sold
    df = orders.merge(books, left_on="book_id", right_on="id")
    df["author_set"] = df["author"].apply(
        lambda x: ", ".join(sorted([a.strip() for a in x.split(",")]))
    )
    author_sales = df.groupby("author_set")["quantity"].sum().sort_values(ascending=False)
    most_popular_author = author_sales.head(1)

    # task5 — best buyer with all aliases
    # one person may have registered multiple times with slightly different info
    u = users[["id", "name", "email", "phone"]].copy()
    u["name"] = u["name"].str.lower().str.strip()
    u["email"] = u["email"].str.lower().str.strip()
    u["phone"] = u["phone"].str.lower().str.strip()

    # initially every user points to themselves
    uid_to_root = {row["id"]: row["id"] for _, row in u.iterrows()}

    # merge users who share the same name, email, or phone
    for col in ["name", "email", "phone"]:
        groups = defaultdict(list)
        for _, row in u.iterrows():
            if row[col]:
                groups[row[col]].append(row["id"])
        for group in groups.values():
            root = group[0]
            for uid in group[1:]:
                uid_to_root[uid] = root   # point duplicates to the first user

    # map each order to its canonical (root) user
    orders["canonical_uid"] = orders["user_id"].map(uid_to_root)

    # find the canonical user with the highest total spending
    spend = orders.groupby("canonical_uid")["paid_price"].sum()
    best_uid = spend.idxmax()

    # collect all user_ids that belong to the best buyer
    best_aliases = sorted([uid for uid, root in uid_to_root.items() if root == best_uid])
    
    daily_revenue.sort_index().plot(kind="line", figsize=(12,5))
    plt.title(f"Daily Revenue Over Time ({folder})")
    plt.ylabel("Revenue ($)")
    plt.xticks(rotation=45)
    plt.show()
    print("top 5 days:\n", top5_days)
    print("unique users:", unique_users)
    print("unique authors:", unique_author_sets)
    print("popular author:\n", most_popular_author)
    print("best buyer's ids:", best_aliases)