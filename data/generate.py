"""Generate labelled bank-transaction descriptions.

    python -m data.generate
"""

import random
import sys
from pathlib import Path

import pandas as pd

# Support both `python data/generate.py` and `python -m data.generate`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from glc.accounts import ACCOUNT_NAMES

# account -> list of (merchant, [statement descriptions])
CATALOG = {

    # 4000
    "Product Revenue": [
        ("AMAZON", ["AMAZON PAYOUT", "AMZN MARKETPLACE PAYMENT"]),
        ("SHOPIFY", ["SHOPIFY PAYOUT", "SHOPIFY TRANSFER"]),
        ("STRIPE", ["STRIPE TRANSFER", "STRIPE PAYOUT"]),
        ("EBAY", ["EBAY SELLER PAYMENT", "EBAY PAYOUT"]),
        ("WALMART", ["WALMART MARKETPLACE", "WMT MARKETPLACE PAYOUT"]),
        ("ETSY", ["ETSY DEPOSIT", "ETSY SELLER PAYMENT"]),
        ("SQUARE", ["SQUARE INC DEPOSIT", "SQUARE TRANSFER"]),
        ("PAYPAL", ["PAYPAL TRANSFER", "PAYPAL INST XFER"]),
    ],

    # 4100
    "Service Revenue": [
        ("ACME CORP", ["ACME CORP INV 1043", "ACME CORPORATION"]),
        ("BRIGHTPATH", ["BRIGHTPATH LLC INV 2210", "BRIGHTPATH LLC"]),
        ("NORTHWIND", ["NORTHWIND TRADERS INV 877", "NORTHWIND TRADERS"]),
        ("QUICKBOOKS", ["QB PAYMENT DEPOSIT", "INTUIT PAYMENT"]),
        ("FRESHBOOKS", ["FRESHBOOKS PAYMENT", "FRESHBOOKS DEPOSIT"]),
        ("ZOHO", ["ZOHO CORP", "ZOHO PAYOUT"]),
        ("WISE", ["WISE BUSINESS TRANSFER", "WISE INC"]),
        ("BLUE HARBOR", ["BLUE HARBOR GROUP INV 3301", "BLUE HARBOR GROUP"]),
    ],

    # 5000
    "Cost of Goods Sold": [
        ("WHOLESALE CENTRAL", ["WHOLESALE CENTRAL", "PACIFIC SUPPLY CO"]),
        ("COSTCO", ["COSTCO WHOLESALE", "COSTCO BUSINESS"]),
        ("SAM'S CLUB", ["SAMS CLUB #6612", "SAMS CLUB WHOLESALE"]),
        ("SYSCO", ["SYSCO FOODS", "SYSCO CORP"]),
        ("U-LINE", ["ULINE SUPPLIES", "U-LINE ORDER"]),
        ("GLOBAL INDUSTRIAL", ["GLOBAL INDUSTRIAL", "GLOBAL IND SUPPLY"]),
        ("RESTAURANT DEPOT", ["RESTAURANT DEPOT", "RD WHOLESALE"]),
        ("ALIBABA", ["ALIBABA.COM", "ALIEXPRESS ORDER"]),
    ],

    # 6000
    "Salaries and Wages": [
        ("ADP", ["ADP PAYROLL", "ADP WAGE PAYMENT"]),
        ("GUSTO", ["GUSTO PAYROLL", "GUSTO NET PAY"]),
        ("PAYCHEX", ["PAYCHEX PAYROLL", "PAYCHEX DIRECT DEPOSIT"]),
        ("QUICKBOOKS", ["QB PAYROLL", "INTUIT PAYROLL"]),
        ("RIPPLING", ["RIPPLING PAYROLL", "RIPPLING NET PAY"]),
        ("WORKDAY", ["WORKDAY PAYROLL", "WORKDAY PAYMENT"]),
        ("PAYLOCITY", ["PAYLOCITY PAYROLL", "PAYLOCITY WAGES"]),
        ("JUSTWORKS", ["JUSTWORKS PAYROLL", "JUSTWORKS INC"]),
    ],

    # 6050
    "Payroll Taxes": [
        ("IRS", ["IRS USATAXPYMT", "US TREASURY EFTPS"]),
        ("NY DTF", ["NYS DTF WT", "NYS DTF WITHHOLDING"]),
        ("EDD", ["CA EDD DEBIT", "EDD DEPTAX"]),
        ("ADP", ["ADP TAX PAYMENT", "ADP TAX WITHDRAWAL"]),
        ("GUSTO", ["GUSTO TAX PAYMENT", "GUSTO TAX DEBIT"]),
        ("PAYCHEX", ["PAYCHEX TAX PAYMENT", "PAYCHEX TAX DEBIT"]),
        ("PAYLOCITY", ["PAYLOCITY TAX PAYMENT", "PAYLOCITY TAX WITHDRAWAL"]),
        ("QUICKBOOKS", ["QB TAX PAYMENT", "INTUIT TAX DEBIT"]),
    ],

    # 6100
    "Rent": [
        ("GREYSTAR", ["GREYSTAR MGMT", "GREYSTAR MANAGEMENT"]),
        ("CBRE", ["CBRE INC", "CBRE GROUP"]),
        ("JLL", ["JLL PROPERTY MANAGEMENT", "JONES LANG LASALLE"]),
        ("AVALON", ["AVALONBAY", "AVALONBAY COMMUNITIES"]),
        ("EQUITY RESIDENTIAL", ["EQR PROPERTIES", "EQUITY RESIDENTIAL"]),
        ("PROLOGIS", ["PROLOGIS LP", "PROLOGIS INC"]),
        ("SIMON PROPERTY", ["SIMON PROPERTY GROUP", "SIMON PROPERTY"]),
        ("HARBOR PROPERTIES", ["HARBOR PROPERTIES LLC RENT", "HARBOR PROPERTIES LLC"]),
    ],

    # 6200
    "Software Subscriptions": [
        ("MICROSOFT", ["MSFT *MICROSOFT 365", "MICROSOFT 365"]),
        ("ADOBE", ["ADOBE CREATIVE CLOUD", "ADOBE *ACROPRO"]),
        ("SLACK", ["SLACK TECHNOLOGIES", "SLACK T02AB3CD"]),
        ("ZOOM", ["ZOOM.US 888-799-9666", "ZOOM VIDEO"]),
        ("NOTION", ["NOTION LABS", "NOTION.SO"]),
        ("CANVA", ["CANVA PRO", "CANVA* I0412"]),
        ("SALESFORCE", ["SALESFORCE.COM", "SALESFORCE INC"]),
        ("ASANA", ["ASANA INC", "ASANA.COM"]),
    ],

    # 6250
    "Office Supplies": [
        ("STAPLES", ["STAPLES STORE", "STAPLES.COM"]),
        ("OFFICE DEPOT", ["OFFICE DEPOT", "ODP BUSINESS"]),
        ("AMAZON", ["AMZN MKTP US*2K4AB1C", "AMZN BUSINESS"]),
        ("WALMART", ["WAL-MART #2281", "WALMART.COM"]),
        ("TARGET", ["TARGET STORE", "TARGET 00021412"]),
        ("BEST BUY", ["BEST BUY BUSINESS", "BESTBUY.COM"]),
        ("QUILL", ["QUILL.COM", "QUILL CORP"]),
        ("W.B. MASON", ["W B MASON CO", "WB MASON"]),
    ],

    # 6300
    "Utilities": [
        ("LADWP", ["LADWP BILL PAYMENT", "LOS ANGELES DWP"]),
        ("SOUTHERN CALIFORNIA EDISON", ["SO CAL EDISON CO", "SCE PAYMENT"]),
        ("SOCALGAS", ["SOCALGAS PAYMENT", "SOUTHERN CALIF GAS"]),
        ("WATER AUTHORITY", ["SDCWA PAYMENT", "SAN DIEGO CTY WATER"]),
        ("PG&E", ["PGANDE WEB ONLINE", "PG&E EZ-PAY"]),
        ("CON EDISON", ["CON ED OF NY", "CONSOLIDATED EDISON"]),
        ("WASTE MANAGEMENT", ["WM WASTE SERVICES", "WASTE MANAGEMENT"]),
        ("REPUBLIC SERVICES", ["REPUBLIC SERVICES", "REPUBLIC WASTE"]),
    ],

    # 6350
    "Insurance": [
        ("STATE FARM", ["STATE FARM INSURANCE", "STATEFARM PREMIUM"]),
        ("ALLSTATE", ["ALLSTATE INSURANCE", "ALLSTATE PREMIUM"]),
        ("GEICO", ["GEICO COMMERCIAL", "GEICO INSURANCE"]),
        ("PROGRESSIVE", ["PROGRESSIVE INSURANCE", "PROGRESSIVE COMMERCIAL"]),
        ("HISCOX", ["HISCOX INC", "HISCOX PREMIUM"]),
        ("HARTFORD", ["HARTFORD INSURANCE", "HARTFORD PREMIUM"]),
        ("TRAVELERS", ["TRAVELERS INSURANCE", "TRAVELERS PREMIUM"]),
        ("LIBERTY MUTUAL", ["LIBERTY MUTUAL INS", "LIBERTY PREMIUM"]),
    ],

    # 6400
    "Marketing and Advertising": [
        ("GOOGLE", ["GOOGLE ADS", "GOOGLE*ADWORDS"]),
        ("META", ["META ADS", "FACEBK *2QXR8"]),
        ("LINKEDIN", ["LINKEDIN ADS", "LINKEDIN *P4TZ"]),
        ("TIKTOK", ["TIKTOK ADS", "TIKTOK*BIZ"]),
        ("MAILCHIMP", ["MAILCHIMP BILLING", "INTUIT *MAILCHIMP"]),
        ("HUBSPOT", ["HUBSPOT INC", "HUBSPOT PAYMENT"]),
        ("YELP", ["YELP INC", "YELP BUSINESS"]),
        ("VISTAPRINT", ["VISTAPRINT", "VISTAPR*VISTAPRINT.COM"]),
    ],

    # 6450
    "Travel Expenses": [
        ("UNITED", ["UNITED AIRLINES", "UNITED 0162345"]),
        ("SOUTHWEST", ["SOUTHWEST AIRLINES", "SOUTHWES 5268841"]),
        ("MARRIOTT", ["MARRIOTT HOTELS", "COURTYARD BY MARRIOTT"]),
        ("UBER", ["UBER *TRIP", "UBER TRIP HELP.UBER.COM"]),
        ("DELTA", ["DELTA AIR LINES", "DELTA AIR TICKET"]),
        ("HILTON", ["HILTON HOTELS", "HILTON GARDEN INN"]),
        ("LYFT", ["LYFT RIDE", "LYFT.COM"]),
        ("AVIS", ["AVIS RENT A CAR", "AVIS CAR RENTAL"]),
    ],

    # 6500
    "Professional Fees": [
        ("DELOITTE", ["DELOITTE CONSULTING", "DELOITTE LLP"]),
        ("KPMG", ["KPMG ADVISORY", "KPMG LLP"]),
        ("PWC", ["PWC CONSULTING", "PRICEWATERHOUSECOOPERS"]),
        ("EY", ["ERNST AND YOUNG", "EY LLP"]),
        ("LEGALZOOM", ["LEGALZOOM*ORDER", "LEGALZOOM.COM"]),
        ("THOMSON REUTERS", ["THOMSON REUTERS", "THOMSON REUTERS WEST"]),
        ("BENCH", ["BENCH ACCOUNTING", "BENCH.CO"]),
        ("CHEN & ASSOCIATES", ["CHEN & ASSOCIATES CPA", "CHEN ASSOC CPA"]),
    ],

    # 6550
    "Repairs and Maintenance": [
        ("HOME DEPOT", ["THE HOME DEPOT #6612", "HOMEDEPOT.COM"]),
        ("LOWES", ["LOWES HOME IMPROVEMENT", "LOWES.COM"]),
        ("ACE HARDWARE", ["ACE HARDWARE STORE", "ACE HARDWARE"]),
        ("GRAINGER", ["GRAINGER 0423", "WW GRAINGER"]),
        ("FASTENAL", ["FASTENAL COMPANY", "FASTENAL CO01"]),
        ("SERVPRO", ["SERVPRO SERVICES", "SERVPRO OF DOWNTOWN"]),
        ("RAPID ROOTER", ["RAPID ROOTER PLUMBING", "RAPID ROOTER INC"]),
        ("COOLAIR HVAC", ["COOLAIR HVAC INC", "COOLAIR MECHANICAL"]),
    ],

    # 6600
    "Telephone and Internet": [
        ("AT&T", ["ATT BUSINESS WIRELESS", "AT&T BILL PAYMENT"]),
        ("VERIZON", ["VERIZON WIRELESS", "VERIZON BUSINESS"]),
        ("T-MOBILE", ["T-MOBILE BUSINESS", "TMOBILE AUTOPAY"]),
        ("COMCAST", ["COMCAST BUSINESS", "XFINITY INTERNET"]),
        ("SPECTRUM", ["SPECTRUM BUSINESS", "CHARTER COMMUNICATIONS"]),
        ("COX", ["COX BUSINESS INTERNET", "COX COMMUNICATIONS"]),
        ("FRONTIER", ["FRONTIER COMMUNICATIONS", "FRONTIER INTERNET"]),
        ("GOOGLE", ["GOOGLE *FIBER", "GOOGLE FIBER"]),
    ],

    # 6650
    "Meals and Entertainment": [
        ("UBER", ["UBER *EATS", "UBER EATS"]),
        ("STARBUCKS", ["STARBUCKS STORE 1234", "STARBUCKS"]),
        ("DOORDASH", ["DOORDASH*ORDER", "DD *DOORDASH"]),
        ("CHIPOTLE", ["CHIPOTLE MEXICAN GRILL", "CHIPOTLE ONLINE"]),
        ("MCDONALDS", ["MCDONALD'S F1234", "MCDONALDS APP"]),
        ("PANERA", ["PANERA BREAD", "PANERA CAFE"]),
        ("GRUBHUB", ["GRUBHUB ORDER", "GRUBHUB.COM"]),
        ("OLIVE GARDEN", ["OLIVE GARDEN 0012", "DARDEN RESTAURANTS"]),
    ],

    # 6700
    "Bank Fees": [
        ("BANK OF AMERICA", ["BOFA SERVICE FEE", "BANK OF AMERICA FEE"]),
        ("CHASE", ["CHASE MONTHLY SERVICE FEE", "JPMORGAN CHASE FEE"]),
        ("WELLS FARGO", ["WF SERVICE CHARGE", "WELLS FARGO FEE"]),
        ("CITI", ["CITI BANK FEE", "CITIBANK SERVICE CHARGE"]),
        ("US BANK", ["US BANK SERVICE FEE", "US BANK CHARGE"]),
        ("STRIPE", ["STRIPE PROCESSING FEE", "STRIPE FEE"]),
        ("PAYPAL", ["PAYPAL TRANSACTION FEE", "PAYPAL MERCHANT FEE"]),
        ("SQUARE", ["SQUARE PROCESSING FEE", "SQ SERVICE FEE"]),
    ],

    # 6750
    "Vehicle Expenses": [
        ("SHELL", ["SHELL OIL", "SHELL GAS STATION"]),
        ("CHEVRON", ["CHEVRON GAS", "CHEVRON SERVICE STATION"]),
        ("EXXON", ["EXXONMOBIL", "EXXON GAS"]),
        ("ARCO", ["ARCO GAS STATION", "ARCO FUEL"]),
        ("AUTOZONE", ["AUTOZONE #3012", "AUTOZONE.COM"]),
        ("O'REILLY", ["O REILLY AUTO PARTS", "ORLY AUTO"]),
        ("JIFFY LUBE", ["JIFFY LUBE SERVICE", "JIFFYLUBE"]),
        ("PEP BOYS", ["PEP BOYS AUTO", "PEPBOYS SERVICE"]),
    ],

    # 6800
    "Training and Education": [
        ("UDEMY", ["UDEMY INC", "UDEMY.COM"]),
        ("COURSERA", ["COURSERA.ORG", "COURSERA INC"]),
        ("LINKEDIN", ["LINKEDIN LEARNING", "LNKD*LEARNING"]),
        ("PLURALSIGHT", ["PLURALSIGHT LLC", "PLURALSIGHT.COM"]),
        ("DATACAMP", ["DATACAMP INC", "DATACAMP.COM"]),
        ("EDX", ["EDX INC", "EDX.ORG"]),
        ("GENERAL ASSEMBLY", ["GENERAL ASSEMBLY", "GENERAL ASSEMB SPACE"]),
        ("AMAZON", ["AWS TRAINING", "AWS SKILL BUILDER"]),
    ],

    # 6850
    "Cloud Hosting": [
        ("AMAZON", ["AMAZON WEB SERVICES", "AWS.AMAZON.CO"]),
        ("MICROSOFT", ["MICROSOFT AZURE", "MSFT *AZURE"]),
        ("GOOGLE", ["GOOGLE CLOUD PLATFORM", "GOOGLE *CLOUD"]),
        ("DIGITALOCEAN", ["DIGITALOCEAN.COM", "DIGITAL OCEAN"]),
        ("HEROKU", ["HEROKU *A1B2C3", "HEROKU.COM"]),
        ("CLOUDFLARE", ["CLOUDFLARE INC", "CLOUDFLARE.COM"]),
        ("LINODE", ["LINODE.COM", "AKAMAI LINODE"]),
        ("VULTR", ["VULTR HOLDINGS", "VULTR.COM"]),
    ],
}

TEMPLATES = [
    "{name}",
    "POS {name} {city} {state}",
    "PURCHASE AUTHORIZED ON {date} {name} CARD {card}",
    "ACH DEBIT {name}",
    "RECURRING PAYMENT {name}",
    "DEBIT CARD PURCHASE {name} {state}",
]
INCOME_TEMPLATES = ["{name}", "ACH CREDIT {name}", "DEPOSIT {name}", "REMOTE DEPOSIT {name}"]
NO_REFUNDS = {"Product Revenue", "Service Revenue", "Salaries and Wages", "Payroll Taxes"}
CITIES = ["SEATTLE", "LOS ANGELES", "NEW YORK", "AUSTIN", "CHICAGO", "DENVER", "BOSTON"]
STATES = ["CA", "NY", "TX", "WA", "IL", "CO", "MA"]


def render(name, rng, account=None):
    """Put a merchant spelling into a random bank template."""
    if account in ["Product Revenue", "Service Revenue"]:
        template = rng.choice(INCOME_TEMPLATES)
    else:
        template = rng.choice(TEMPLATES)
    date = f"{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}"
    card = f"{rng.randint(0, 9)}{rng.randint(0, 9)}{rng.randint(0, 9)}{rng.randint(0, 9)}"
    city = rng.choice(CITIES)
    state = rng.choice(STATES)
    return template.format(name=name, date=date, card=card, city=city, state=state)


def add_noise(text, rng, is_refund):
    """Make it look like a real statement."""


    if is_refund:
        text = "REFUND " + text

    if rng.random() < 0.05:
        text = text.lower()
    return text


def generate_rows(n_rows=8000, seed=42):
    rng = random.Random(seed)
    rows = []
    for _ in range(n_rows):
        account = rng.choice(ACCOUNT_NAMES)
        merchant, spellings = rng.choice(CATALOG[account])
        # Refunds happen on purchases, not on income or payroll.
        is_refund = account not in NO_REFUNDS and rng.random() < 0.04
        name = rng.choice(spellings)
        if rng.random() < 0.2:
            name = name[: rng.randint(8, max(8, len(name)))]
        text = add_noise(render(name, rng, account), rng, is_refund)
        # Ensure the text is not empty
        if not text:
            text = "UNKNOWN TRANSACTION"
        rows.append({"description": text, "account": account, "merchant": merchant})

    return pd.DataFrame(rows)



from pathlib import Path


def split_by_merchant(df, seed=42):
    """Assign every merchant to exactly one of train / val / test."""
    rng = random.Random(seed)
    assigned = {}                      # merchant -> "train" / "val" / "test"
    for account in ACCOUNT_NAMES:
        merchants = sorted(df.loc[df.account == account, "merchant"].unique())
        rng.shuffle(merchants)
        # TODO 1: which splits does this account already have?
        #   (look up assigned.get(m) for each of its merchants)
        account_splits = {assigned.get(m) for m in merchants}

        # TODO 2: for "test" then "val": if the account has none yet,
        #   take the next unassigned merchant and put it there
        for split_name in ("test","val"):
            if split_name not in account_splits:
                for m in merchants:
                    if assigned.get(m) is None:
                        assigned[m] = split_name
                        break
        # TODO 3: any merchant still unassigned -> "train"
        for m in merchants:
            if assigned.get(m) is None:
                assigned[m] = "train"
    split = df["merchant"].map(assigned)
    return {name: df[split == name].reset_index(drop=True)
            for name in ("train", "val", "test")}

if __name__ == "__main__":
    df = generate_rows()
    splits = split_by_merchant(df)
    for name, part in splits.items():
        part.to_csv(Path("data") / f"{name}.csv", index=False)
        print(f"{name:5s} {len(part):5d} rows  {part.merchant.nunique():3d} merchants")