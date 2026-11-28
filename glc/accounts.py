"""The 20 ledger accounts the classifier chooses between.

Numbers follow the chart of accounts from month-end-close-agent (Project 2).
"""

# (account_id, name)
ACCOUNTS = [
    (4000, "Product Revenue"),
    (4100, "Service Revenue"),

    (5000, "Cost of Goods Sold"),

    (6000, "Salaries and Wages"),
    (6050, "Payroll Taxes"),
    (6100, "Rent"),
    (6200, "Software Subscriptions"),

    (6250, "Office Supplies"),
    (6300, "Utilities"),
    (6350, "Insurance"),
    (6400, "Marketing and Advertising"),
    (6450, "Travel Expenses"),
    (6500, "Professional Fees"),
    (6550, "Repairs and Maintenance"),
    (6600, "Telephone and Internet"),
    (6650, "Depreciation Expense"),
    (6700, "Bank Fees"),
    (6750, "Vehicle Expenses"),
    (6800, "Training and Education"),
    (6850, "Miscellaneous Expenses"),
]
ACCOUNT_NAMES = [name for _, name in ACCOUNTS]
ACCOUNT_IDS = {name: account_id for account_id, name in ACCOUNTS}