# A Streamlit sales dashboard for students

This example takes the sales case study a step further. Students use the same filtering and grouping they have already practised, then place the results on a page with controls and interactive charts.

The dashboard uses **Streamlit**, **pandas**, and **Plotly Express**. All the Python is in **one file: `app.py`**. The dataset is included, so students can run it before changing anything.

## 1. Run it in VS Code

Use a computer with Python 3.10 or later and VS Code. If Python is not installed, install it from https://www.python.org/downloads/. On Windows, select the option to add Python to PATH if the installer offers it.

1. Extract the downloaded teaching ZIP. Open the resulting `Streamlit_Sales_Classroom` folder. It contains:

   | File | What it is for |
   |---|---|
   | `app.py` | The whole dashboard |
   | `requirements.txt` | The three packages to install |
   | `Sales-Analysis-Dataset.zip` | The supplied sales files; leave this ZIP as it is |
   | `START_HERE.md` | This guide |

2. Open VS Code. Choose **File → Open Folder** and select `Streamlit_Sales_Classroom`.
3. If prompted, install Microsoft's **Python** extension. You do not need the Jupyter extension for this app.
4. Choose **Terminal → New Terminal**. Check that the terminal is in the folder containing `app.py`.
5. Run this command and wait for it to finish:

   ```bash
   python -m pip install -r requirements.txt
   ```

6. Start the dashboard:

   ```bash
   python -m streamlit run app.py
   ```

7. The dashboard should open in your browser. If it does not, open the **Local URL** printed in the terminal, usually `http://localhost:8501`.
8. Keep the terminal running. Stop the app with **Ctrl+C** when you finish.

On a computer where the command is `python3`, use `python3` in both commands. On Windows, `py -m pip ...` and `py -m streamlit ...` are alternatives if `python` is unavailable.

Use the terminal command above to start the app. VS Code's ordinary **Run Python File** button does not start a Streamlit app in the right way.

The first package installation needs an internet connection. The supplied dataset is read from your computer; you do not upload it to a service to use this local dashboard.

### An optional separate environment

If students already know virtual environments, they can create one first:

```bash
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell, or `source .venv/bin/activate` on macOS/Linux. Then run the two installation/start commands above. A virtual environment is useful for keeping project packages separate, but is not another concept students need to learn before their first dashboard.

## 2. What about Google Colab?

For **this Streamlit version, use VS Code**. Streamlit runs a small web server. Making that server accessible from a hosted Colab runtime adds port-sharing or tunnelling setup, which makes this lesson harder to run.

The earlier notebook dashboard can stay in Colab. This example teaches the next step: run a `.py` file locally and use its page in a browser. Students still write only Python.

## 3. What is on the dashboard?

The sidebar controls the whole page. Choose a month range and one or more cities and products. All cities/products are selected at the start. Clear a selection to see the app's empty-result message.

The four cards show **revenue**, **matching orders**, **units sold**, and **revenue per matching order**. Five tabs keep the page manageable:

| Tab | What students can find |
|---|---|
| Sales overview | Monthly revenue, revenue by city, and three short observations calculated from the selection |
| Products | Ranking by revenue or units, a revenue-share doughnut, a bubble chart, and a city/product treemap |
| Sales patterns | Revenue by hour, a grouped comparison of the leading cities, and a product/month heatmap |
| Order values | An order-value histogram and a choice of box plot or violin plot |
| Data and notes | Matching rows, a CSV download, and a description of the dataset |

There are **11 charts on the page**. Switching from box to violin gives students another view without adding another panel.

### How to interact with the charts

- **Hover** to read values and names.
- **Drag** on a regular Cartesian chart to zoom into a region. **Double-click** to restore its view.
- **Click a legend name** to hide/show that series where a legend is present.
- **Click a city rectangle in the treemap** to look at its products; use the path at the top to return.
- Use the sidebar to update **all tabs**. Zooming or clicking a chart changes that chart's view; it does not filter the other charts.
- In Products, change the ranking measure and number of products. These controls affect the ranking chart only.
- In Order values, change the approximate histogram bin count or switch between box and violin.

## 4. The main idea behind the code

Read `app.py` from top to bottom. It follows this order:

1. Import the tools and set the page title.
2. Load the ZIP, clean the rows, and create useful columns.
3. Read the sidebar choices.
4. Keep the matching rows in `selected`.
5. Calculate the cards and small summary tables.
6. Draw charts in each tab.

When a widget changes, Streamlit runs the script again with the new choice. The load function has `@st.cache_data` above it so Streamlit can reuse the cleaned data instead of reading all 12 files again each time. The filters and chart calculations still run again.

Start with the filtering block. Every card and chart comes from these same selected rows:

```python
selected = df[
    df["Month"].between(months[0], months[1])
    & df["City"].isin(cities)
    & df["Product"].isin(products)
].copy()
```

Read it as: keep rows where the month is in the chosen range **and** the city is in the chosen list **and** the product is in the chosen list. `&` means “and” for these pandas conditions. `.isin()` checks membership in a list. `.copy()` gives the result its own DataFrame.

### The Streamlit commands students need first

| Command | Plain meaning |
|---|---|
| `st.title()` / `st.write()` | Put a heading or text on the page |
| `st.sidebar.multiselect()` | Let the viewer choose several names |
| `st.sidebar.slider()` | Let the viewer choose a range |
| `st.columns(4)` | Make four spaces next to each other |
| `st.metric()` | Display a label and number |
| `st.tabs()` | Split the page into named sections |
| `st.plotly_chart(fig)` | Put an interactive Plotly figure on the page |
| `st.dataframe()` | Display a sortable table |
| `st.download_button()` | Let the viewer save the selected rows |
| `st.warning()` and `st.stop()` | Explain an empty selection and stop before calculating invalid results |

`with overview:` means “put the following indented lines inside the Overview tab.” The same idea places a chart inside one of the two columns.

### The chart pattern repeats

Most charts use the same three steps. For the city bar chart:

```python
city_sales = selected.groupby("City", as_index=False)["Sales"].sum()
fig = px.bar(city_sales, x="Sales", y="City", orientation="h")
st.plotly_chart(fig, width="stretch")
```

First calculate a small table, then make a figure, then display it. `as_index=False` keeps City as an ordinary column, so Plotly can refer to it by name. The finished app sorts the table and adds a title and labels.

Students can use their Matplotlib knowledge to choose the right chart. Plotly Express changes how the figure is drawn; the question and the pandas grouping remain familiar.

## 5. Explain the numbers before the charts

**One row is a product line. One order can have several lines. Quantity can also be greater than one.**

| Order | Product | Quantity | Unit price | Line revenue |
|---|---|---:|---:|---:|
| 101 | Phone | 1 | $700 | $700 |
| 101 | Cable | 2 | $15 | $30 |
| 102 | Cable | 1 | $15 | $15 |

For all products, this example has **$745 revenue, two orders, and four units**. Revenue per order is **$372.50**. Counting rows would give three, so the app uses `nunique()` on Order ID to count orders.

With a Cable filter, the figures become **$45 revenue, two matching orders, and three units**. Revenue per matching order is **$22.50**. That is cable revenue within the matching orders, rather than the complete basket's value. This is why the app describes what the product filter does.

The histogram adds selected lines by Order ID first. The box/violin chart intentionally uses **individual product-line revenue**, and its label says so.

## 6. What each chart is useful for

| Chart | Read it this way | A question to ask students |
|---|---|---|
| Monthly line | Position shows revenue; the line shows change through time | Which month has the highest recorded revenue? |
| City bar | Longer bars mean greater revenue | How concentrated are sales across cities? |
| Product ranking bar | Compare the selected leading products | Does the leader change when you rank by units? |
| Doughnut | Slice size shows share of selected revenue | How much comes from the top five products? |
| Bubble | X is units, Y is revenue, bubble size is mean unit price | Can a product sell fewer units but make more revenue? |
| Treemap | Rectangle size shows revenue; cities contain products | Which products account for a city's sales? |
| Hourly area | Height shows revenue at each recorded hour | Which purchase hours are busiest? |
| Grouped bars | Colours compare up to three leading cities month by month | Do the leading cities follow similar monthly patterns? |
| Heatmap | Darker product/month cells mean greater revenue | Are there strong months for several products? |
| Histogram | Bar height counts order totals within a value interval | Are most orders small, with a few large ones? |
| Box plot | Read the median, middle half, whiskers, and unusual values | How does product-line value vary? |
| Violin plot | Wider parts show where values are more concentrated | What extra information does the shape add? |

The doughnut always uses the five highest-revenue selected products plus **Other products**. It does not change to unit share when the ranking selector changes. That keeps the revenue-share question consistent.

The grouped bar chart uses only the top three cities by selected revenue to keep it readable. Other cities remain in the rest of the dashboard. The bubble's mean unit price is an ordinary mean across product lines, not a quantity-weighted price.

## 7. Use these checks in class

With all months, cities, and products selected, the supplied dataset gives:

| Measure | Expected result |
|---|---:|
| 2019 product lines | 185,916 |
| Revenue | $34,483,365.68 |
| Distinct orders | 178,406 |
| Units sold | 209,038 |
| Revenue per matching order | $193.29 |

Then try:

1. **Boston only, all months/products:** revenue should be **$3,660,315.12**, with **19,088 orders** and **22,524 units**.
2. **Boston and iPhone only:** revenue should be **$527,100.00**, with **751 orders** and **753 units**.
3. Change the month range and confirm every tab uses it.
4. Remove every city. The app should show a helpful message instead of a broken chart.
5. Switch the product ranking from revenue to units. Explain the difference.
6. Change Box plot to Violin plot. The filter selection and cards should stay the same.
7. Download the filtered CSV. Add its Sales column and compare the result with the Revenue card.

If values differ, first check the sidebar selections and whether you are using the supplied dataset.

## 8. How the data is prepared

The supplied ZIP contains 12 monthly CSVs. The app reads them directly without extracting files onto disk, joins their rows, converts numbers and dates, and removes **900 invalid or blank lines**. Repeated header rows become invalid dates/numbers and are removed in that step.

It then leaves out **34 valid product lines from 1 January 2020**. This lesson deliberately uses 2019 so month numbers 1–12 have a single meaning. To use several years later, group by year and month together rather than month number alone.

The derived columns are:

```python
df["Sales"] = df["Quantity Ordered"] * df["Price Each"]
df["Month"] = df["Order Date"].dt.month
df["Hour"] = df["Order Date"].dt.hour
```

City is extracted from the address with its state, keeping Portland (ME) separate from Portland (OR). Exact duplicate lines are retained, following the original case-study preparation. Order IDs are treated as unique order identifiers across the files.

The loader is written for these supplied files, their US date format, and their six column names. Students can change charts freely; adapting it to an unrelated dataset means changing the loader too. If you replace the data while the server is running, restart the app or clear Streamlit's cache so it reloads the files.

## 9. Keep the interpretation sensible

- Revenue is not profit. The files have no cost information.
- A high revenue month tells you what was recorded, not why it happened.
- A zero means no matching recorded sales. It can also reflect missing source coverage.
- Product revenue depends on units and prices, so the bubble chart does not establish an independent causal relationship.
- A point outside box-plot whiskers can be a genuine large purchase.
- Order timestamps show recorded purchase hours, not proof of the best advertising time.
- Small or constant-value selections may produce a very narrow violin; a box plot can be easier to read in that case.

## 10. A manageable teaching sequence

| Part | What students do |
|---|---|
| Run it first | Start the app, use filters, and explain two charts |
| Read the main flow | Find the loading, filtering, cards, summaries, and tabs in `app.py` |
| Trace one chart | Follow selected rows → grouped table → Plotly figure → Streamlit display |
| Make a small change | Change a title, ranking length, or chart colour |
| Add one useful feature | Add a city count card or a daily sales chart |
| Check their work | Try one known selection and write a finding with evidence |

Do not ask students to write all 11 charts from memory. Start with the Overview tab and add the others as a second lesson. The other charts repeat the same structure.

Suggested exercises:

1. Add a card for the number of cities with matching sales: `selected['City'].nunique()`.
2. Change the hourly area chart to a line chart. Explain whether the message changes.
3. Add a daily revenue chart by grouping `Order Date` at day level.
4. Replace the treemap with a stacked city/product bar chart and compare readability.
5. Write a short finding using one filter selection, its exact revenue, and one limitation.

## Troubleshooting

| Problem | What to do |
| `python` is not recognised | Try `py` on Windows or `python3` on macOS/Linux; check the Python installation |
| A package is missing | Run the installation command in the same terminal/environment used to start the app |
| `app.py` cannot be found | Open the terminal in the extracted project folder |
| The dataset cannot be read | Keep the inner `Sales-Analysis-Dataset.zip` beside `app.py`; do not rename it |
| Browser does not open | Copy the terminal's Local URL into the browser |
| No matching sales | Select at least one city/product or widen the month range |
| Chart changes do not appear after editing | Save `app.py` and accept Streamlit's rerun prompt if shown |
| Port 8501 is busy | Stop an earlier app with Ctrl+C, or use `python -m streamlit run app.py --server.port 8502` |

## Official references

- Installation and starting an app: https://docs.streamlit.io/get-started/installation/command-line
- How Streamlit runs a script: https://docs.streamlit.io/get-started/fundamentals/main-concepts
- Interactive chart display: https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart
- Plotly Express charts: https://plotly.com/python/plotly-express/

