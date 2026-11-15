from pathlib import Path
import zipfile

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Electronics sales", page_icon="📊", layout="wide")


# Read the files once. Streamlit keeps the result ready when a filter changes.
@st.cache_data
def load_data():
    zip_path = Path(__file__).parent / "Sales-Analysis-Dataset.zip"
    tables = []
    with zipfile.ZipFile(zip_path) as archive:
        for filename in archive.namelist():
            if filename.endswith(".csv") and not filename.startswith("__MACOSX/"):
                with archive.open(filename) as file:
                    tables.append(pd.read_csv(file, dtype={"Order ID": "string"}))

    df = pd.concat(tables, ignore_index=True)
    original_rows = len(df)
    df["Quantity Ordered"] = pd.to_numeric(
        df["Quantity Ordered"], errors="coerce"
    )  # errors="coerce", If an entry cannot be converted, mark it as missing instead of stopping the program.
    df["Price Each"] = pd.to_numeric(df["Price Each"], errors="coerce")
    df["Order Date"] = pd.to_datetime(
        df["Order Date"], format="%m/%d/%y %H:%M", errors="coerce"
    )
    df = df.dropna(
        subset=[
            "Order ID",
            "Product",
            "Quantity Ordered",
            "Price Each",
            "Order Date",
            "Purchase Address",
        ]
    ).copy()
    removed = original_rows - len(df)
    outside_year = (df["Order Date"].dt.year != 2019).sum()
    df = df[df["Order Date"].dt.year == 2019].copy()

    df["Sales"] = df["Quantity Ordered"] * df["Price Each"]
    df["Month"] = df["Order Date"].dt.month
    df["Hour"] = df["Order Date"].dt.hour
    address = df["Purchase Address"].str.split(",")
    df["City"] = (
        address.str[1].str.strip() + " (" + address.str[2].str.strip().str[:2] + ")"
    )  # Dallas (TX)
    return df, removed, outside_year


st.title("Electronics sales dashboard")
st.write(
    "Choose a few filters, then explore when, where, and what the stores sold in 2019."
)
try:
    df, removed, outside_year = load_data()
except (OSError, ValueError, zipfile.BadZipFile) as error:
    st.error(f"Could not read the dataset: {error}")
    st.info(
        "Keep Sales-Analysis-Dataset.zip in the same folder as app.py. Use the supplied ZIP."
    )
    st.stop()

# Choose the rows to use throughout the dashboard.
st.sidebar.header("Choose your data")
months = st.sidebar.slider("Months: 1 = Jan, 12 = Dec", 1, 12, (1, 12))
city_names = sorted(df["City"].unique())
product_names = sorted(df["Product"].unique())
cities = st.sidebar.multiselect("Cities", city_names, default=city_names)
products = st.sidebar.multiselect("Products", product_names, default=product_names)
st.sidebar.caption(
    "All cities and products are selected at the start. Remove names to narrow the view."
)

selected = df[  # It creates a table called selected containing only rows that match all three conditions.
    df["Month"].between(months[0], months[1])
    & df["City"].isin(cities)
    & df["Product"].isin(products)
].copy()

if selected.empty:
    st.warning(
        "No sales match these choices. Select at least one city and product, or widen the month range."
    )
    st.stop()

st.caption(
    f"2019 · Months {months[0]}–{months[1]} · {len(selected):,} matching product lines"
)
st.caption(
    "Hover over charts to read values. Drag to zoom; double-click to reset. "
    "Click legend names to hide or show a series. Sidebar filters update every tab."
)

# The four headline numbers use the same selected rows as the charts.
revenue = selected["Sales"].sum()
orders = selected["Order ID"].nunique()
units = selected["Quantity Ordered"].sum()
average_order = revenue / orders
c1, c2, c3, c4 = st.columns(4)
c1.metric("Revenue", f"${revenue:,.2f}")
c2.metric("Matching orders", f"{orders:,}")
c3.metric("Units sold", f"{units:,.0f}")
c4.metric("Revenue per matching order", f"${average_order:,.2f}")
st.caption(
    "Amounts are in US dollars. An order can contain several product lines. "
    "With a product filter, revenue and revenue/order include only those products. Revenue is not profit."
)

# Prepare the small summary tables that the charts will use.
month_numbers = list(range(months[0], months[1] + 1))
monthly = selected.groupby("Month", as_index=False)["Sales"].sum()
monthly = monthly.set_index("Month").reindex(month_numbers, fill_value=0).reset_index()
city_sales = selected.groupby("City", as_index=False)["Sales"].sum()
product_sales = selected.groupby("Product", as_index=False).agg(
    {"Sales": "sum", "Quantity Ordered": "sum", "Price Each": "mean"}
)
product_sales = product_sales.rename(columns={"Price Each": "Average price"})
order_values = selected.groupby("Order ID", as_index=False)["Sales"].sum()

overview, product_tab, timing, order_tab, data_tab = st.tabs(
    ["Sales overview", "Products", "Sales patterns", "Order values", "Data and notes"]
)

with overview:
    st.subheader("How are sales changing?")
    fig = px.line(
        monthly,
        x="Month",
        y="Sales",
        markers=True,
        title="Monthly revenue",
        labels={"Sales": "Revenue (USD)"},
    )
    fig.update_xaxes(
        tickmode="linear", dtick=1
    )  # This changes the horizontal-axis labels.
    st.plotly_chart(fig, width="stretch")

    fig = px.bar(
        city_sales.sort_values("Sales"),
        x="Sales",
        y="City",
        orientation="h",
        title="Revenue by city",
        labels={"Sales": "Revenue (USD)"},
    )
    st.plotly_chart(fig, width="stretch")

    best_month = monthly.loc[monthly["Sales"].idxmax()]
    best_city = city_sales.loc[city_sales["Sales"].idxmax()]
    best_product = product_sales.loc[product_sales["Sales"].idxmax()]
    st.subheader("A few things to notice")
    st.write(
        f"• Highest-revenue month in this selection: {int(best_month['Month'])}, "
        f"with ${best_month['Sales']:,.2f}."
    )
    st.write(
        f"• Highest-revenue city: {best_city['City']}, with ${best_city['Sales']:,.2f}."
    )
    st.write(
        f"• Highest-revenue product: {best_product['Product']}, with ${best_product['Sales']:,.2f}."
    )
    st.caption(
        "These are observations from the selected records. The charts alone do not explain why sales changed."
    )

with product_tab:
    st.subheader("Which products sell well?")
    left_control, right_control = st.columns(2)
    with left_control:
        ranking = st.selectbox("Rank products by", ["Revenue", "Units sold"])
    with right_control:
        top_n = st.slider("Products in the ranking chart", 1, 19, 5)
    measure = "Sales" if ranking == "Revenue" else "Quantity Ordered"
    top_products = product_sales.nlargest(top_n, measure).sort_values(measure)

    left, right = st.columns(2)
    with left:
        fig = px.bar(
            top_products,
            x=measure,
            y="Product",
            orientation="h",
            title=f"Top {len(top_products)} products by {ranking.lower()}",
            labels={"Sales": "Revenue (USD)", "Quantity Ordered": "Units sold"},
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        # Put smaller products together so the ring does not have too many slices.
        shares = product_sales.nlargest(5, "Sales")[["Product", "Sales"]].reset_index(
            drop=True
        )
        other_sales = product_sales["Sales"].sum() - shares["Sales"].sum()
        if other_sales > 0.001:
            shares.loc[len(shares)] = ["Other products", other_sales]
        fig = px.pie(
            shares,
            names="Product",
            values="Sales",
            hole=0.45,  # hole=0.45 sets the size of the centre opening.
            title="Revenue share: five leading products and the rest",
        )
        st.plotly_chart(fig, width="stretch")

    fig = px.scatter(
        product_sales,
        x="Quantity Ordered",
        y="Sales",
        size="Average price",
        hover_name="Product",
        size_max=45,
        title="Units sold and revenue: one bubble per product",
        labels={
            "Quantity Ordered": "Units sold",
            "Sales": "Revenue (USD)",
            "Average price": "Mean unit price across product lines (USD)",
        },
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Bubble size shows mean unit price. Compare revenue and units; a product can lead in one and not the other."
    )

    tree_data = selected.groupby(["City", "Product"], as_index=False)["Sales"].sum()
    fig = px.treemap(
        tree_data,
        path=["City", "Product"],
        values="Sales",
        title="Revenue by city and product: click a city to look inside",
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Larger rectangles mean more revenue. Treemap clicks change this chart's view; they do not filter other charts."
    )
    st.caption(
        "The ranking controls change the ranking chart only. Revenue share, bubbles, and treemap use every selected product."
    )

with timing:
    st.subheader("When do people buy?")
    hourly = selected.groupby("Hour", as_index=False)["Sales"].sum()
    hourly = hourly.set_index("Hour").reindex(range(24), fill_value=0).reset_index()
    fig = px.area(
        hourly,
        x="Hour",
        y="Sales",
        title="Revenue by hour of the day",
        labels={"Hour": "Hour (0–23)", "Sales": "Revenue (USD)"},
    )
    fig.update_xaxes(tickmode="linear", dtick=2)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Hours come from the recorded order timestamps. A busy purchase hour does not by itself prove the best time to advertise."
    )

    leading_cities = city_sales.nlargest(3, "Sales")["City"]
    comparison = selected[selected["City"].isin(leading_cities)]
    comparison = comparison.groupby(["Month", "City"], as_index=False)["Sales"].sum()
    fig = px.bar(
        comparison,
        x="Month",
        y="Sales",
        color="City",
        barmode="group",
        title="Monthly comparison: up to three leading cities in this selection",
        labels={"Sales": "Revenue (USD)"},
    )
    fig.update_xaxes(tickmode="linear", dtick=1)
    st.plotly_chart(fig, width="stretch")

    heat = selected.pivot_table(
        index="Product", columns="Month", values="Sales", aggfunc="sum", fill_value=0
    )
    heat = heat.reindex(columns=month_numbers, fill_value=0)
    fig = px.imshow(
        heat,
        aspect="auto",
        color_continuous_scale="Blues",
        title="Product revenue across months",
        height=max(350, len(heat) * 24),
        labels={"x": "Month", "y": "Product", "color": "Revenue (USD)"},
    )
    fig.update_xaxes(tickmode="linear", dtick=1)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Darker cells have higher revenue. This is a sales heatmap, not a correlation matrix Zero means no matching recorded sales; check source coverage before drawing conclusions"
    )

with order_tab:
    st.subheader("How much do orders contain?")
    bins = st.slider(
        "Histogram bins (approximate)", 5, 60, 25
    )  # This creates a slider for the histogram’s requested bin count.- Minimum: 5- Maximum: 60- Starting value: 25
    fig = px.histogram(
        order_values,
        x="Sales",
        nbins=bins,
        title="Selected-product revenue per order",
        labels={"Sales": "Selected-product revenue per order (USD)"},
    )
    fig.update_layout(yaxis_title="Number of orders")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Lines belonging to the same order are added before drawing the histogram. "
        "With a product filter, each order total contains only the chosen products."
    )

    shape = st.radio(
        "Compare product-line values using",
        ["Box plot", "Violin plot"],
        horizontal=True,
    )
    if shape == "Box plot":
        fig = px.box(
            selected,
            x="Product",
            y="Sales",
            points="outliers",
            title="Product-line revenue: median, spread, and unusual values",
        )
    else:
        fig = px.violin(
            selected,
            x="Product",
            y="Sales",
            box=True,
            points=False,
            title="Product-line revenue: shape of the distribution",
        )
    fig.update_layout(yaxis_title="Revenue per product line (USD)")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "These observations are product lines, not whole orders. "
        "An unusual value may be a genuine bulk purchase. Narrow or flat violins can occur when values repeat."
    )

with data_tab:
    st.subheader("Check the rows behind the charts")
    st.write(
        "The table shows matching product lines. Sort a column by clicking its heading."
    )
    columns = [
        "Order ID",
        "Order Date",
        "City",
        "Product",
        "Quantity Ordered",
        "Price Each",
        "Sales",
    ]
    st.dataframe(selected[columns], hide_index=True, width="stretch")
    st.download_button(
        "Download these rows as CSV",
        data=selected[columns].to_csv(index=False).encode("utf-8"),
        file_name="selected_sales.csv",
        mime="text/csv",
    )

    st.subheader("About this data")
    st.write(
        f"The supplied ZIP contains 12 monthly CSV files. Cleaning removed {removed:,} "
        f"invalid or blank lines. We left out {outside_year:,} valid lines dated outside 2019."
    )
    st.write(
        f"The dashboard starts with {len(df):,} product lines from 2019. "
        "Exact duplicate lines are retained, as in the original case-study preparation."
    )
    st.write(
        "Order IDs are treated as unique order identifiers across the files. "
        "The data has revenue and quantities, but no costs, profit, stock levels, or customer identities."
    )
    st.write(
        "Use the sidebar to filter the whole dashboard. Hover, zoom, and legend clicks work within individual charts."
    )
