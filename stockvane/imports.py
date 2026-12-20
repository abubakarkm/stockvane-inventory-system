"""Importing data from an EPOS system or spreadsheet, and barcode helpers.

Column names in uploaded files are matched flexibly (e.g. "Qty", "Quantity",
"Units sold" all work), so exports from most EPOS systems can be used as-is.
"""

from __future__ import annotations

from difflib import get_close_matches

import numpy as np
import pandas as pd

SYNONYMS = {
    "sku": ["sku", "code", "item code", "product code", "plu", "id"],
    "barcode": ["barcode", "ean", "upc", "gtin", "bar code", "item code", "ean code"],
    "name": ["name", "product", "product name", "item", "item name", "description",
             "item description", "product description"],
    "qty": ["qty", "quantity", "units", "sold", "quantity sold", "units sold", "count",
            "qty delivered", "delivered", "quantity delivered", "received", "qty received",
            "quantity received", "qty shipped", "shipped"],
    "brand": ["brand", "manufacturer", "make"],
    "category": ["category", "department", "group", "type"],
    "variant": ["variant", "strength", "size", "option"],
    "supplier": ["supplier", "vendor", "distributor"],
    "price": ["price", "retail price", "sell price", "selling price", "rrp"],
    "unit_cost": ["cost", "unit cost", "cost price", "buy price", "purchase price"],
    "target": ["target", "par", "par level", "min stock", "reorder level"],
}


def ean13(number: int, prefix: str = "200") -> str:
    """A valid EAN-13 barcode. Prefix 200 is reserved for in-store use."""
    body = f"{prefix}{number:09d}"[:12]
    total = sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate(body))
    return body + str((10 - total % 10) % 10)


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to standard names using SYNONYMS."""
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower().replace("_", " ")
        for std, names in SYNONYMS.items():
            if key in names and std not in rename.values():
                rename[col] = std
                break
    return df.rename(columns=rename)


def _full_name(products: pd.DataFrame) -> pd.Series:
    return (products["brand"].astype(str) + " " + products["product"].astype(str) + " "
            + products["variant"].astype(str)).str.lower().str.strip()


def match_products(df: pd.DataFrame, products: pd.DataFrame, fuzzy: bool = True) -> pd.Series:
    """Return the matching SKU for each row (by barcode, then SKU, then name)."""
    by_barcode = dict(zip(products.get("barcode", pd.Series(dtype=str)).astype(str),
                          products["sku"]))
    by_sku = {s.lower(): s for s in products["sku"].astype(str)}
    by_name = dict(zip(_full_name(products), products["sku"]))
    by_short = dict(zip((products["product"].astype(str) + " " + products["variant"].astype(str))
                        .str.lower().str.strip(), products["sku"]))

    def find(row):
        if "barcode" in row and pd.notna(row["barcode"]):
            code = str(row["barcode"]).strip().split(".")[0]
            if code in by_barcode:
                return by_barcode[code]
        if "sku" in row and pd.notna(row["sku"]):
            s = str(row["sku"]).strip().lower()
            if s in by_sku:
                return by_sku[s]
        if "name" in row and pd.notna(row["name"]) and str(row["name"]).strip():
            n = " ".join(str(row["name"]).lower().split())
            hit = by_name.get(n) or by_short.get(n)
            if hit:
                return hit
            # Close spelling (e.g. supplier abbreviations): fuzzy match on full name
            close = get_close_matches(n, list(by_name), n=1, cutoff=0.82) if fuzzy else []
            if close:
                return by_name[close[0]]
        return None

    return df.apply(find, axis=1)


def parse_sales(raw: pd.DataFrame, products: pd.DataFrame):
    """Turn an EPOS sales export into units sold per SKU.

    Returns (sales, unmatched): sales has columns sku, qty (summed per product);
    unmatched holds rows that could not be linked to a product.
    """
    df = normalise_columns(raw.copy())
    if "qty" not in df:
        raise ValueError("No quantity column found. Name it Qty, Quantity or Units sold.")
    if not {"barcode", "sku", "name"} & set(df.columns):
        raise ValueError("No product column found. Include Barcode, SKU or Product name.")
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce").fillna(0)
    df["sku_match"] = match_products(df, products)
    unmatched = df[df["sku_match"].isna()].drop(columns="sku_match")
    sales = (df.dropna(subset=["sku_match"]).groupby("sku_match", as_index=False)["qty"].sum()
             .rename(columns={"sku_match": "sku"}))
    sales["qty"] = sales["qty"].clip(lower=0).round().astype(int)
    return sales, unmatched


def parse_products(raw: pd.DataFrame, products: pd.DataFrame):
    """Split an uploaded product list into updates (existing) and new products."""
    df = normalise_columns(raw.copy())
    if "name" in df and "product" not in df:
        df["product"] = df["name"]
    if "product" not in df:
        raise ValueError("No product name column found. Name it Product or Name.")
    for col, default in [("brand", ""), ("variant", ""), ("category", "Other"),
                         ("supplier", "Unassigned"), ("price", 0.0), ("unit_cost", 0.0),
                         ("target", 3)]:
        if col not in df:
            df[col] = default
        df[col] = df[col].fillna(default)
    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0.0)
    df["unit_cost"] = pd.to_numeric(df["unit_cost"], errors="coerce").fillna(0.0)
    df["target"] = pd.to_numeric(df["target"], errors="coerce").fillna(3).astype(int)
    df["name"] = (df["brand"].astype(str) + " " + df["product"].astype(str) + " "
                  + df["variant"].astype(str)).str.strip()
    df["sku_match"] = match_products(df, products, fuzzy=False)
    cols = ["brand", "product", "variant", "category", "supplier", "price", "unit_cost", "target"]
    if "barcode" in df:
        df["barcode"] = df["barcode"].astype(str).str.split(".").str[0]
        cols.append("barcode")
    updates = df.dropna(subset=["sku_match"])[["sku_match"] + cols].rename(
        columns={"sku_match": "sku"})
    new = df[df["sku_match"].isna()][cols]
    return updates, new


SALES_TEMPLATE = pd.DataFrame({
    "Date": ["2026-12-14", "2026-12-14", "2026-12-15"],
    "Barcode": ["", "", ""],
    "Product": ["Elfliq Strawberry Kiwi 20mg", "Lost Mary BM6000 Menthol Kit",
                "Maryliq Peach Ice 20mg"],
    "Qty": [3, 2, 1],
})

PRODUCTS_TEMPLATE = pd.DataFrame({
    "Barcode": ["5012345678900", ""],
    "Brand": ["Elfliq", "Vaporesso"],
    "Product": ["Watermelon Ice", "XROS 5 Mini"],
    "Variant": ["20mg", "Kit"],
    "Category": ["E-liquid", "Pod kit"],
    "Supplier": ["Greenline Wholesale", "Atlantic Device Distributors"],
    "Price": [5.00, 28.00],
    "Cost": [2.10, 13.00],
    "Target": [3, 2],
})


def sample_delivery_note(lines: pd.DataFrame, products: pd.DataFrame, seed: int) -> pd.DataFrame:
    """A realistic supplier delivery note for a purchase order, with the usual
    small problems: a short line, sometimes a missing line or an extra item."""
    rng = np.random.default_rng(seed)
    p = products.set_index("sku")
    rows = []
    for _, ln in lines.iterrows():
        qty = int(ln["ordered"])
        r = rng.random()
        if r < 0.07:
            continue                        # line missing from the delivery
        if r < 0.27 and qty > 1:
            qty = max(1, qty - int(rng.integers(1, 3)))   # short-delivered
        info = p.loc[ln["sku"]]
        rows.append({"Item Code": info["barcode"],
                     "Description": f"{info['brand']} {info['product']} {info['variant']}".upper(),
                     "Qty Delivered": qty})
    if rng.random() < 0.35:                 # an item that wasn't ordered
        extra = p[~p.index.isin(lines["sku"])].sample(1, random_state=seed).iloc[0]
        rows.append({"Item Code": extra["barcode"],
                     "Description": f"{extra['brand']} {extra['product']} {extra['variant']}".upper(),
                     "Qty Delivered": int(rng.integers(1, 4))})
    return pd.DataFrame(rows)
