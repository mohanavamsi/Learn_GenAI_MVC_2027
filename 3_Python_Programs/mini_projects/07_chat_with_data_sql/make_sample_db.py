"""Create sales.db: a small SQLite database of an online learning shop (customers, products, a year of orders).
Run once:  python make_sample_db.py      (the same data every time: the random seed is fixed)"""
import datetime
import pathlib
import random
import sqlite3

DB = pathlib.Path(__file__).with_name("sales.db")
random.seed(42)
CITIES = ["Hyderabad", "Bengaluru", "Mumbai", "Delhi", "Chennai", "Pune", "Kolkata", "Kochi"]
PRODUCTS = [("GenAI Course", "Course", 4999), ("Python Basics", "Course", 1999), ("Data Science Course", "Course", 6999),
            ("Interview Prep Pack", "Course", 2499), ("Prompt Engineering Workshop", "Workshop", 1499),
            ("RAG Bootcamp", "Workshop", 3499), ("Agents Masterclass", "Workshop", 3999),
            ("1:1 Mentoring Hour", "Mentoring", 2000), ("Resume Review", "Mentoring", 999),
            ("Hands-On LLMs Book", "Book", 1450), ("Python Crash Course Book", "Book", 899)]
FIRST = ["Aarav", "Diya", "Kabir", "Ananya", "Vivaan", "Isha", "Arjun", "Meera", "Rohan", "Sara", "Kiran", "Priya"]
LAST = ["Sharma", "Reddy", "Iyer", "Khan", "Patel", "Nair", "Gupta", "Rao", "Das", "Singh"]

DB.unlink(missing_ok=True)
con = sqlite3.connect(DB)
con.executescript("""
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT, signup_date TEXT);
CREATE TABLE products  (id INTEGER PRIMARY KEY, name TEXT, category TEXT, price INTEGER);
CREATE TABLE orders    (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id),
                        product_id INTEGER REFERENCES products(id), quantity INTEGER, order_date TEXT);
""")
start = datetime.date(2026, 1, 1)
customers = [(i, f"{random.choice(FIRST)} {random.choice(LAST)}", random.choice(CITIES),
              str(start + datetime.timedelta(days=random.randint(0, 300)))) for i in range(1, 81)]
con.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", customers)
con.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", [(i, *p) for i, p in enumerate(PRODUCTS, 1)])
orders = []
for i in range(1, 601):
    month_boost = random.random() < 0.3                          # more sales in the second half of the year
    day = random.randint(150, 333) if month_boost else random.randint(0, 333)
    orders.append((i, random.randint(1, 80), random.randint(1, len(PRODUCTS)),
                   random.choice([1, 1, 1, 2]), str(start + datetime.timedelta(days=day))))
con.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", orders)
con.commit()
print(f"Created {DB.name}: {len(customers)} customers, {len(PRODUCTS)} products, {len(orders)} orders")
