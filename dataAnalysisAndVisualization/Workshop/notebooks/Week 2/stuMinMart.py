import numpy as np
import pandas as pd

products = [
    (101, "Soap", 40),
    (102, "Shampoo", 120),
    (103, "Toothpaste", 60),
    (104, "Hair Oil", 90)
]

sales_today = {
    101: 15,
    102: 5,
    103: 10
}

product_lookup = {}

for pid, name, price in products:
    product_lookup[pid] = (name, price)

total_revenue = 0

for pid, quantity in sales_today.items():
    price = product_lookup[pid][1]
    total_revenue = total_revenue + (price * quantity)

unique_products = set()

for pid in sales_today:
    name = product_lookup[pid][0]
    unique_products.add(name)

best_pid = None
best_qty = 0

for pid, quantity in sales_today.items():
    if quantity > best_qty:
        best_qty = quantity
        best_pid = pid

best_name = product_lookup[best_pid][0]


sorted_products = products.copy()

for i in range(len(sorted_products)):
    for j in range(i + 1, len(sorted_products)):
        if sorted_products[i][2] > sorted_products[j][2]:
            sorted_products[i], sorted_products[j] = \
                sorted_products[j], sorted_products[i]

product_ids = []
names = []
prices = []
quantities = []

for pid, quantity in sales_today.items():
    product_ids.append(pid)
    names.append(product_lookup[pid][0])
    prices.append(product_lookup[pid][1])
    quantities.append(quantity)

prices = np.array(prices)
quantities = np.array(quantities)

revenue = prices * quantities

df = pd.DataFrame({
    "Product_ID": product_ids,
    "Name": names,
    "Price": prices,
    "Quantity": quantities,
    "Revenue": revenue
})

print("MiniMart Daily Sales Report")
print("---------------------------")

print("Total Revenue:", total_revenue)

print("Unique Products Sold:", unique_products)

print("Best-Selling Product:", best_name)
print("Quantity Sold:", best_qty)

print("\nProducts Sorted by Price:")

for product in sorted_products:
    print(product[1], "-", product[2])


print("\nSales DataFrame:")
print(df)