"""Generate the Tableau packaged workbook (BuildingEnergy.twbx) from tableau/data/*.csv.

The workbook is written as TWB XML and zipped together with the CSVs, so it
opens offline in Tableau Desktop / Tableau Public without any extra setup.

Run from the project root (after prepare_tableau_data.py):
    python tableau/build_workbook.py
"""
from __future__ import annotations

import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
import re
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
OUT_TWB = HERE / "BuildingEnergy.twb"
OUT_TWBX = HERE / "BuildingEnergy.twbx"
PKG_DATA_DIR = "Data/tableau_data"  # folder inside the .twbx

ENERGY_METERS = ["Electricity", "Chilled water", "Hot water", "Steam", "Gas"]
MAIN_USAGES = ["Education", "Office", "Entertainment/public assembly", "Lodging/residential", "Public services"]


def a(v) -> str:
    """XML attribute value (single-quoted, like Tableau writes)."""
    return "'" + escape(str(v), {"'": "&apos;", '"': "&quot;"}) + "'"


def gid() -> str:
    return "{" + str(uuid.uuid4()).upper() + "}"


# --------------------------------------------------------------------------- datasources
@dataclass
class Field:
    name: str
    datatype: str  # string | real | integer | date
    role: str  # dimension | measure
    type: str  # nominal | ordinal | quantitative
    caption: str
    default_format: str | None = None
    semantic_role: str | None = None
    aggregation: str | None = None


@dataclass
class Calc:
    name: str
    caption: str
    formula: str
    datatype: str = "real"
    role: str = "measure"
    type: str = "quantitative"
    default_format: str | None = None


@dataclass
class Datasource:
    key: str
    caption: str
    filename: str
    fields: list[Field]
    calcs: list[Calc] = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"federated.{self.key}"

    @property
    def conn(self) -> str:
        return f"textscan.{self.key}"

    @property
    def table(self) -> str:
        return self.filename.replace(".", "#")

    @property
    def obj_id(self) -> str:
        return self.filename.replace(".", "_") + "_" + uuid.uuid5(uuid.NAMESPACE_URL, self.filename).hex.upper()

    def f(self, name: str):
        for x in self.fields + self.calcs:
            if x.name == name:
                return x
        raise KeyError(f"{self.key}: no field {name}")


REMOTE_TYPE = {"string": 129, "real": 5, "integer": 20, "date": 133}
DEFAULT_AGG = {"string": "Count", "real": "Sum", "integer": "Sum", "date": "Year"}


def column_xml(fl: Field | Calc) -> str:
    attrs = [f"caption={a(fl.caption)}", f"datatype={a(fl.datatype)}"]
    if fl.default_format:
        attrs.append(f"default-format={a(fl.default_format)}")
    attrs += [f"name={a('[' + fl.name + ']')}", f"role={a(fl.role)}"]
    if isinstance(fl, Field) and fl.semantic_role:
        attrs.append(f"semantic-role={a(fl.semantic_role)}")
    attrs.append(f"type={a(fl.type)}")
    if isinstance(fl, Calc):
        return (f"<column {' '.join(attrs)}>\n"
                f"  <calculation class='tableau' formula={a(fl.formula)} />\n</column>")
    return f"<column {' '.join(attrs)} />"


def relation_xml(ds: Datasource) -> str:
    cols = "\n".join(
        f"    <column datatype={a(f.datatype)} name={a(f.name)} ordinal='{i}' />" for i, f in enumerate(ds.fields)
    )
    return (f"<relation connection={a(ds.conn)} name={a(ds.filename)} table={a('[' + ds.table + ']')} type='table'>\n"
            f"  <columns character-set='UTF-8' header='yes' locale='en_GB' separator=','>\n{cols}\n  </columns>\n"
            f"</relation>")


def datasource_xml(ds: Datasource) -> str:
    md = [f"""<metadata-record class='capability'>
  <remote-name />
  <remote-type>0</remote-type>
  <parent-name>[{ds.filename}]</parent-name>
  <remote-alias />
  <aggregation>Count</aggregation>
  <contains-null>true</contains-null>
  <attributes>
    <attribute datatype='string' name='character-set'>&quot;UTF-8&quot;</attribute>
    <attribute datatype='string' name='collation'>&quot;en_GB&quot;</attribute>
    <attribute datatype='string' name='field-delimiter'>&quot;,&quot;</attribute>
    <attribute datatype='string' name='header-row'>&quot;true&quot;</attribute>
    <attribute datatype='string' name='locale'>&quot;en_GB&quot;</attribute>
    <attribute datatype='string' name='single-char'>&quot;&quot;</attribute>
  </attributes>
</metadata-record>"""]
    for i, f in enumerate(ds.fields):
        extra = ""
        if f.datatype == "string":
            extra = "\n  <scale>1</scale>\n  <width>1073741823</width>"
        elif f.datatype == "real":
            extra = "\n  <precision>15</precision>"
        tail = "\n  <collation flag='0' name='LEN_RGB' />" if f.datatype == "string" else ""
        md.append(f"""<metadata-record class='column'>
  <remote-name>{escape(f.name)}</remote-name>
  <remote-type>{REMOTE_TYPE[f.datatype]}</remote-type>
  <local-name>[{escape(f.name)}]</local-name>
  <parent-name>[{ds.filename}]</parent-name>
  <remote-alias>{escape(f.name)}</remote-alias>
  <ordinal>{i}</ordinal>
  <local-type>{f.datatype}</local-type>
  <aggregation>{DEFAULT_AGG[f.datatype]}</aggregation>{extra}
  <contains-null>true</contains-null>{tail}
  <object-id>[{ds.obj_id}]</object-id>
</metadata-record>""")
    cols = "\n".join(column_xml(f) for f in ds.fields + ds.calcs)
    rel = relation_xml(ds)
    return f"""<datasource caption={a(ds.caption)} inline='true' name={a(ds.name)} version='18.1'>
  <connection class='federated'>
    <named-connections>
      <named-connection caption={a(ds.filename)} name={a(ds.conn)}>
        <connection class='textscan' directory={a(PKG_DATA_DIR)} filename={a(ds.filename)} password='' server='' />
      </named-connection>
    </named-connections>
{indent(rel, 4)}
    <metadata-records>
{indent(chr(10).join(md), 6)}
    </metadata-records>
  </connection>
  <aliases enabled='yes' />
{indent(cols, 2)}
  <column caption={a(ds.filename)} datatype='table' name={a('[__tableau_internal_object_id__].[' + ds.obj_id + ']')} role='measure' type='quantitative' />
  <layout dim-ordering='alphabetic' measure-ordering='alphabetic' show-structure='true' />
  <semantic-values>
    <semantic-value key='[Country].[Name]' value='&quot;United Kingdom&quot;' />
  </semantic-values>
  <object-graph>
    <objects>
      <object caption={a(ds.filename)} id={a(ds.obj_id)}>
        <properties context=''>
{indent(rel, 10)}
        </properties>
      </object>
    </objects>
  </object-graph>
</datasource>"""


def indent(text: str, n: int) -> str:
    pad = " " * n
    return "\n".join(pad + line if line else line for line in text.splitlines())


S, R, I, D = "string", "real", "integer", "date"
DIM, MEA = "dimension", "measure"
NOM, ORD, QUA = "nominal", "ordinal", "quantitative"

BUILDINGS = Datasource("buildings", "Buildings", "buildings.csv", [
    Field("building_id", S, DIM, NOM, "Building"),
    Field("site_id", S, DIM, NOM, "Site"),
    Field("primaryspaceusage", S, DIM, NOM, "Space Usage"),
    Field("sub_primaryspaceusage", S, DIM, NOM, "Sub Usage"),
    Field("sqm", R, MEA, QUA, "Floor Area (m²)", "n#,##0"),
    Field("lat", R, MEA, QUA, "Latitude", semantic_role="[Geographical].[Latitude]"),
    Field("lng", R, MEA, QUA, "Longitude", semantic_role="[Geographical].[Longitude]"),
    Field("timezone", S, DIM, NOM, "Timezone"),
    Field("yearbuilt", R, DIM, ORD, "Year Built", "n0"),
    Field("numberoffloors", R, MEA, QUA, "Floors"),
    Field("n_meters", I, MEA, QUA, "Meters Installed"),
    Field("elec_annual_kwh", R, MEA, QUA, "Electricity (kWh/yr)", "n#,##0"),
    Field("elec_completeness", R, MEA, QUA, "Electricity Completeness", "p0.0%"),
    Field("elec_eui", R, MEA, QUA, "Electricity Intensity (kWh/m²/yr)", "n#,##0"),
    Field("elec_eui_rank", R, DIM, ORD, "Intensity Rank", "n0"),
    Field("elec_top15", S, DIM, NOM, "Top 15 Intensity"),
    Field("eui_band", S, DIM, NOM, "Intensity Band"),
    Field("usage_group", S, DIM, NOM, "Usage Group"),
], [
    Calc("Calculation_FloorAreaM", "Floor Area (million m²)", "SUM([sqm]) / 1000000", default_format="n#,##0.00"),
    Calc("Calculation_ElecGWh", "Electricity (GWh/yr)", "SUM([elec_annual_kwh]) / 1000000", default_format="n#,##0"),
])

BUILDING_METERS = Datasource("building_meters", "Building Meters", "building_meters.csv", [
    Field("building_id", S, DIM, NOM, "Building"),
    Field("meter", S, DIM, NOM, "Meter"),
    Field("completeness", R, MEA, QUA, "Data Completeness", "p0%"),
    Field("avg_hourly_reading", R, MEA, QUA, "Avg Hourly Reading", "n#,##0.0"),
    Field("annual_consumption", R, MEA, QUA, "Annualised Consumption", "n#,##0"),
    Field("site_id", S, DIM, NOM, "Site"),
    Field("primaryspaceusage", S, DIM, NOM, "Space Usage"),
    Field("sqm", R, MEA, QUA, "Floor Area (m²)", "n#,##0"),
    Field("intensity_per_sqm", R, MEA, QUA, "Intensity per m²", "n#,##0.0"),
])

SITE_DAILY = Datasource("site_daily", "Site Daily", "site_daily.csv", [
    Field("date", D, DIM, ORD, "Date"),
    Field("site_id", S, DIM, NOM, "Site"),
    Field("meter", S, DIM, NOM, "Meter"),
    Field("avg_hourly_per_building", R, MEA, QUA, "Avg Hourly Reading per Building", "n#,##0.0"),
    Field("buildings_reporting", I, MEA, QUA, "Buildings Reporting"),
    Field("seasonal_index", R, MEA, QUA, "Seasonal Index (1 = site average)", "n0.00"),
    Field("avg_temp_c", R, MEA, QUA, "Avg Temperature (°C)", "n0.0"),
    Field("min_temp_c", R, MEA, QUA, "Min Temperature (°C)", "n0.0"),
    Field("max_temp_c", R, MEA, QUA, "Max Temperature (°C)", "n0.0"),
    Field("precip_mm", R, MEA, QUA, "Precipitation (mm)", "n0.0"),
    Field("temp_bin_c", R, DIM, QUA, "Daily Mean Temperature (°C, 2° bins)", "n0"),
])

LOAD_PROFILE = Datasource("load_profile", "Load Profile", "load_profile.csv", [
    Field("meter", S, DIM, NOM, "Meter"),
    Field("primaryspaceusage", S, DIM, NOM, "Space Usage"),
    Field("weekday_num", I, MEA, QUA, "Weekday Number"),
    Field("weekday", S, DIM, NOM, "Weekday"),
    Field("is_weekend", S, DIM, NOM, "Day Type"),
    Field("hour", I, DIM, ORD, "Hour of Day"),
    Field("load_index", R, MEA, QUA, "Load Index (unweighted)", "n0.00"),
    Field("n_buildings", I, MEA, QUA, "Buildings"),
    Field("load_index_x_n", R, MEA, QUA, "Load Index x Buildings"),
], [
    Calc("Calculation_LoadIndex", "Load Index (1 = building average)",
         "SUM([load_index_x_n]) / SUM([n_buildings])", default_format="n0.00"),
])

DATASOURCES = [BUILDINGS, BUILDING_METERS, SITE_DAILY, LOAD_PROFILE]


# --------------------------------------------------------------------------- worksheets
DERIV_PREFIX = {"None": "none", "Sum": "sum", "Avg": "avg", "CountD": "ctd", "Count": "cnt", "User": "usr",
                "Month-Trunc": "tmn", "Median": "med"}


@dataclass
class CI:
    """A column instance (a field placed on a shelf with a derivation)."""
    ds: Datasource
    col: str
    deriv: str
    kind: str  # nk / ok / qk

    @property
    def inst(self) -> str:
        return f"[{DERIV_PREFIX[self.deriv]}:{self.col}:{self.kind}]"

    @property
    def ref(self) -> str:
        return f"[{self.ds.name}].{self.inst}"

    def xml(self) -> str:
        t = {"nk": NOM, "ok": ORD, "qk": QUA}[self.kind]
        return (f"<column-instance column={a('[' + self.col + ']')} derivation={a(self.deriv)} "
                f"name={a(self.inst)} pivot='key' type={a(t)} />")


def dim(ds, col, kind="nk"):
    return CI(ds, col, "None", kind)


def agg(ds, col, how="Sum"):
    return CI(ds, col, how, "qk")


def calc(ds, col):
    return CI(ds, col, "User", "qk")


@dataclass
class Sheet:
    name: str
    ds: Datasource
    title: str
    mark: str
    rows: str = ""
    cols: str = ""
    encodings: list[tuple[str, CI]] = field(default_factory=list)
    filters: list[tuple[CI, list[str]]] = field(default_factory=list)
    sort: tuple[CI, CI, str] | None = None
    extra_cis: list[CI] = field(default_factory=list)
    shelf_cis: list[CI] = field(default_factory=list)
    label: str | None = None  # customized-label formatted-text runs (xml)
    show_labels: bool = False
    refline: str | None = None
    mapsource: bool = False
    pane_style: str = ""
    table_style: str = ""
    caption: str | None = None

    def all_cis(self) -> list[CI]:
        seen, out = set(), []
        for ci in self.shelf_cis + [c for _, c in self.encodings] + [c for c, _ in self.filters] + self.extra_cis + (
                [self.sort[0], self.sort[1]] if self.sort else []):
            if ci.inst not in seen:
                seen.add(ci.inst)
                out.append(ci)
        return out


def sheet_xml(sh: Sheet) -> str:
    ds = sh.ds
    cis = sh.all_cis()
    used_cols = []
    for ci in cis:
        fl = ds.f(ci.col)
        refs = re.findall(r"\[([^\]]+)\]", fl.formula) if isinstance(fl, Calc) else []
        for c in refs + [ci.col]:
            if c not in used_cols:
                used_cols.append(c)
    deps = "\n".join(column_xml(ds.f(c)) for c in used_cols) + "\n" + "\n".join(ci.xml() for ci in cis)

    filters = []
    for ci, members in sh.filters:
        gf = "\n".join(
            f"  <groupfilter function='member' level={a(ci.inst)} member={a(chr(34) + m + chr(34))} />" for m in members)
        filters.append(f"""<filter class='categorical' column={a(ci.ref)}>
  <groupfilter function='union' user:ui-domain='database' user:ui-enumeration='inclusive' user:ui-marker='enumerate'>
{indent(gf, 2)}
  </groupfilter>
</filter>""")
    sort = ""
    if sh.sort:
        c, u, d = sh.sort
        sort = f"<sort class='computed' column={a(c.ref)} direction={a(d)} using={a(u.ref)} />"
    slices = ""
    if sh.filters:
        slices = "<slices>\n" + "\n".join(f"  <column>{escape(ci.ref)}</column>" for ci, _ in sh.filters) + "\n</slices>"
    mapsrc = "<mapsources>\n  <mapsource name='Tableau' />\n</mapsources>" if sh.mapsource else ""

    enc = "\n".join(f"<{k} column={a(ci.ref)} />" for k, ci in sh.encodings)
    enc_xml = f"<encodings>\n{indent(enc, 2)}\n</encodings>" if enc else ""
    label_xml = ""
    if sh.label:
        label_xml = f"<customized-label>\n  <formatted-text>\n{indent(sh.label, 4)}\n  </formatted-text>\n</customized-label>"
    mark_style = ""
    if sh.show_labels or sh.label or sh.pane_style:
        fm = ["<format attr='mark-labels-show' value='true' />", "<format attr='mark-labels-cull' value='true' />"] \
            if (sh.show_labels or sh.label) else []
        mark_style = "<style>\n  <style-rule element='mark'>\n" + indent("\n".join(fm + ([sh.pane_style] if sh.pane_style else [])), 4) + \
                     "\n  </style-rule>\n</style>"
    pane = "\n".join(x for x in [
        "<view>\n  <breakdown value='auto' />\n</view>",
        f"<mark class={a(sh.mark)} />",
        enc_xml,
        sh.refline or "",
        label_xml,
        mark_style,
    ] if x)

    view = "\n".join(x for x in [
        f"<datasources>\n  <datasource caption={a(ds.caption)} name={a(ds.name)} />\n</datasources>",
        mapsrc,
        f"<datasource-dependencies datasource={a(ds.name)}>\n{indent(deps, 2)}\n</datasource-dependencies>",
        "\n".join(filters),
        sort,
        slices,
        "<aggregation value='true' />",
    ] if x)
    rows = f"<rows>{escape(sh.rows)}</rows>" if sh.rows else "<rows />"
    cols = f"<cols>{escape(sh.cols)}</cols>" if sh.cols else "<cols />"
    return f"""<worksheet name={a(sh.name)}>
  <layout-options>
    <title>
      <formatted-text>
        <run bold='true' fontsize='12'>{escape(sh.title)}</run>
      </formatted-text>
    </title>
  </layout-options>
  <table>
    <view>
{indent(view, 6)}
    </view>
    <style>{sh.table_style}</style>
    <panes>
      <pane selection-relaxation-option='selection-relaxation-allow'>
{indent(pane, 8)}
      </pane>
    </panes>
    {rows}
    {cols}
  </table>
  <simple-id uuid={a(gid())} />
</worksheet>"""


def kpi_sheet(name: str, ds: Datasource, ci: CI, caption: str, note: str) -> Sheet:
    label = (f"<run fontcolor='#1f3b57' fontsize='26' bold='true'>&lt;{escape(ci.ref)}&gt;</run>\n"
             f"<run>Æ&#10;</run>\n"
             f"<run fontcolor='#555555' fontsize='10'>{escape(caption)}</run>\n"
             f"<run>Æ&#10;</run>\n"
             f"<run fontcolor='#888888' fontsize='8'>{escape(note)}</run>")
    return Sheet(name, ds, caption, "Text", encodings=[("text", ci)], label=label,
                 pane_style="<format attr='text-align' value='center' />")


B, BM, SD, LP = BUILDINGS, BUILDING_METERS, SITE_DAILY, LOAD_PROFILE

# ---- KPIs
ci_bld = agg(B, "building_id", "CountD")
ci_site = agg(B, "site_id", "CountD")
ci_area = calc(B, "Calculation_FloorAreaM")
ci_gwh = calc(B, "Calculation_ElecGWh")
kpis = [
    kpi_sheet("KPI Buildings", B, ci_bld, "Buildings", "in the cleaned metadata"),
    kpi_sheet("KPI Sites", B, ci_site, "Sites", "North America & Europe"),
    kpi_sheet("KPI Floor Area", B, ci_area, "Million m² floor area", "gross floor area"),
    kpi_sheet("KPI Electricity", B, ci_gwh, "GWh electricity / year", "annualised from 2016-17"),
]

# ---- Site map
ci_lat, ci_lng = agg(B, "lat", "Avg"), agg(B, "lng", "Avg")
ci_site_dim = dim(B, "site_id")
ci_eui_avg = agg(B, "elec_eui", "Avg")
site_map = Sheet(
    "Site Map", B, "Where the buildings are: sites sized by building count, coloured by avg electricity intensity",
    "Circle", rows=ci_lat.ref, cols=ci_lng.ref, shelf_cis=[ci_lat, ci_lng], mapsource=True,
    encodings=[("lod", ci_site_dim), ("size", ci_bld), ("color", ci_eui_avg), ("text", ci_site_dim)],
    show_labels=True,
)

# ---- Treemap of floor area by usage
ci_usage = dim(B, "primaryspaceusage")
ci_sqm = agg(B, "sqm")
treemap = Sheet(
    "Floor Area by Usage", B, "Floor area by space usage (size) and avg electricity intensity (colour)", "Square",
    encodings=[("size", ci_sqm), ("color", ci_eui_avg), ("text", ci_usage), ("text", ci_bld)],
    show_labels=True,
)

# ---- Seasonal small multiples (area)
ci_meter_sd = dim(SD, "meter")
ci_month = CI(SD, "date", "Month-Trunc", "qk")
ci_si = agg(SD, "seasonal_index", "Avg")
seasonal = Sheet(
    "Seasonal Pattern", SD, "Seasonality by meter: monthly consumption relative to each site's average (1.0)",
    "Area", rows=f"({ci_meter_sd.ref} / {ci_si.ref})", cols=ci_month.ref, shelf_cis=[ci_meter_sd, ci_si, ci_month],
    encodings=[("color", ci_meter_sd)], filters=[(ci_meter_sd, ENERGY_METERS)],
)

# ---- Weekly heatmap (electricity)
ci_wd = dim(LP, "weekday")
ci_wdn = agg(LP, "weekday_num", "Avg")
ci_hour_ok = dim(LP, "hour", "ok")
ci_li = calc(LP, "Calculation_LoadIndex")
ci_meter_lp = dim(LP, "meter")
ci_usage_lp = dim(LP, "primaryspaceusage")
heatmap = Sheet(
    "Weekly Load Heatmap", LP, "Electricity load by weekday and hour (1.0 = building's average hour)", "Square",
    rows=ci_wd.ref, cols=ci_hour_ok.ref, shelf_cis=[ci_wd, ci_hour_ok],
    encodings=[("color", ci_li)], filters=[(ci_meter_lp, ["Electricity"])],
    sort=(ci_wd, ci_wdn, "ASC"),
)

# ---- Daily load shape by usage (line)
ci_dtype = dim(LP, "is_weekend")
ci_hour_qk = CI(LP, "hour", "None", "qk")
loadshape = Sheet(
    "Daily Load Shape", LP, "Average daily electricity load shape by space usage: weekdays vs weekends", "Line",
    rows=ci_li.ref, cols=f"({ci_dtype.ref} / {ci_hour_qk.ref})", shelf_cis=[ci_li, ci_dtype, ci_hour_qk],
    encodings=[("color", ci_usage_lp)],
    filters=[(ci_meter_lp, ["Electricity"]), (ci_usage_lp, MAIN_USAGES)],
)

# ---- Temperature response (bubble scatter)
ci_tbin = CI(SD, "temp_bin_c", "None", "qk")
ci_days = agg(SD, "date", "Count")
temp_resp = Sheet(
    "Temperature Response", SD, "Weather sensitivity: relative daily consumption vs outdoor temperature",
    "Circle", rows=ci_si.ref, cols=ci_tbin.ref, shelf_cis=[ci_si, ci_tbin],
    encodings=[("color", ci_meter_sd), ("size", ci_days)], filters=[(ci_meter_sd, ENERGY_METERS)],
)

# ---- Box plot of electricity intensity by usage group
ci_ug = dim(B, "usage_group")
ci_bid = dim(B, "building_id")
ci_eui = agg(B, "elec_eui")
ci_band = dim(B, "eui_band")
boxplot = Sheet(
    "Intensity by Usage", B, "Electricity intensity (kWh/m²/yr) per building, by space usage", "Circle",
    rows=ci_ug.ref, cols=ci_eui.ref, shelf_cis=[ci_ug, ci_eui],
    encodings=[("lod", ci_bid)], filters=[(ci_band, ["Typical (<=1,000)"])],
    sort=(ci_ug, ci_eui_avg, "DESC"),
    refline=(f"<reference-line axis-column={a(ci_eui.ref)} boxplot-mark-exclusion='false' "
             f"boxplot-whisker-type='standard' enable-instant-analytics='true' formula='median' id='refline0' "
             f"label-type='automatic' scope='per-cell' symmetric='false' value-column={a(ci_eui.ref)} z-order='1' />"),
    pane_style="<format attr='mark-transparency' value='110' />",
)
boxplot.extra_cis = [ci_eui_avg]

# ---- Top 15 most intensive buildings (bar)
ci_top = dim(B, "elec_top15")
top15 = Sheet(
    "Top 15 Intensive Buildings", B, "15 most electricity-intensive buildings (check for metering anomalies)", "Bar",
    rows=ci_bid.ref, cols=ci_eui.ref, shelf_cis=[ci_bid, ci_eui],
    encodings=[("color", ci_usage), ("text", ci_eui)], filters=[(ci_top, ["Yes"])],
    sort=(ci_bid, ci_eui, "DESC"), show_labels=True,
)

# ---- Data completeness highlight table
ci_site_bm = dim(BM, "site_id")
ci_meter_bm = dim(BM, "meter")
ci_comp = agg(BM, "completeness", "Avg")
completeness = Sheet(
    "Data Completeness", BM, "Share of hourly readings present after cleaning, by site and meter", "Square",
    rows=ci_site_bm.ref, cols=ci_meter_bm.ref, shelf_cis=[ci_site_bm, ci_meter_bm],
    encodings=[("color", ci_comp), ("text", ci_comp)], show_labels=True,
)

# ---- Meter coverage (bar)
ci_bld_bm = agg(BM, "building_id", "CountD")
coverage = Sheet(
    "Meter Coverage", BM, "Number of buildings with each meter type", "Bar",
    rows=ci_meter_bm.ref, cols=ci_bld_bm.ref, shelf_cis=[ci_meter_bm, ci_bld_bm],
    encodings=[("text", ci_bld_bm)], sort=(ci_meter_bm, ci_bld_bm, "DESC"), show_labels=True,
)

SHEETS = kpis + [site_map, treemap, seasonal, heatmap, loadshape, temp_resp, boxplot, top15, completeness, coverage]


# --------------------------------------------------------------------------- dashboards
class Ids:
    n = 100

    @classmethod
    def next(cls) -> int:
        cls.n += 1
        return cls.n


ZONE_STYLE = """<zone-style>
  <format attr='border-color' value='#000000' />
  <format attr='border-style' value='none' />
  <format attr='border-width' value='0' />
  <format attr='margin' value='4' />
</zone-style>"""


def text_runs(parts: list[tuple[str, str]]) -> str:
    out = []
    for i, (style, txt) in enumerate(parts):
        if i:
            out.append("<run>Æ&#10;</run>")
        out.append(f"<run {style}>{escape(txt)}</run>")
    return "\n".join(out)


def layout(node, x, y, w, h) -> str:
    """node: ('vert'|'horz', [(child, weight), ...]) | ('sheet', name) | ('text', runs) | ('legend', kind, sheet, ref)
    | ('title',). Coordinates are in Tableau's 0..100000 dashboard units."""
    kind = node[0]
    zid = Ids.next()
    geo = f"h='{h}' id='{zid}' w='{w}' x='{x}' y='{y}'"
    if kind in ("vert", "horz"):
        children = node[1]
        total = sum(wt for _, wt in children)
        parts, pos = [], 0
        span = h if kind == "vert" else w
        for i, (child, wt) in enumerate(children):
            size = span - pos if i == len(children) - 1 else round(span * wt / total)
            if kind == "vert":
                parts.append(layout(child, x, y + pos, w, size))
            else:
                parts.append(layout(child, x + pos, y, size, h))
            pos += size
        return f"<zone {geo} param='{kind}' type-v2='layout-flow'>\n{indent(chr(10).join(parts), 2)}\n</zone>"
    if kind == "sheet":
        return f"<zone {geo} name={a(node[1])} show-title='true'>\n{indent(ZONE_STYLE, 2)}\n</zone>"
    if kind == "text":
        return (f"<zone {geo} type-v2='text'>\n  <formatted-text>\n{indent(node[1], 4)}\n  </formatted-text>\n"
                f"{indent(ZONE_STYLE, 2)}\n</zone>")
    if kind == "legend":
        _, ltype, sheet, ref = node
        return f"<zone {geo} name={a(sheet)} param={a(ref)} type-v2={a(ltype)}>\n{indent(ZONE_STYLE, 2)}\n</zone>"
    if kind == "title":
        return f"<zone {geo} type-v2='title' />"
    raise ValueError(kind)


@dataclass
class Dash:
    name: str
    tree: tuple
    width: int = 1300
    height: int = 860

    def sheets(self) -> list[str]:
        out = []

        def walk(n):
            if n[0] in ("vert", "horz"):
                for c, _ in n[1]:
                    walk(c)
            elif n[0] == "sheet":
                out.append(n[1])
        walk(self.tree)
        return out

    def xml(self) -> str:
        root_id = Ids.next()
        inner = layout(self.tree, 0, 0, 100000, 100000)
        return f"""<dashboard enable-sort-zone-taborder='true' name={a(self.name)}>
  <style />
  <size maxheight='{self.height}' maxwidth='{self.width}' minheight='{self.height}' minwidth='{self.width}' />
  <datasources />
  <zones>
    <zone h='100000' id='{root_id}' type-v2='layout-basic' w='100000' x='0' y='0'>
{indent(inner, 6)}
    </zone>
  </zones>
  <simple-id uuid={a(gid())} />
</dashboard>"""


H1 = "bold='true' fontcolor='#1f3b57' fontsize='18'"
P = "fontcolor='#555555' fontsize='10'"


def header(title: str, sub: str):
    return ("text", text_runs([(H1, title), (P, sub)]))


D1 = Dash("1 Portfolio Overview", ("vert", [
    (header("Building Data Genome 2: Portfolio Overview",
            "1,636 buildings across 19 sites, hourly meter data for 2016-2017. "
            "Click a usage in the treemap to filter the KPIs and the map."), 9),
    (("horz", [(("sheet", k.name), 1) for k in kpis]), 15),
    (("horz", [
        (("vert", [(("sheet", "Site Map"), 10),
                   (("horz", [(("legend", "color", "Site Map", ci_eui_avg.ref), 1),
                              (("legend", "size", "Site Map", ci_bld.ref), 1)]), 2)]), 11),
        (("vert", [(("sheet", "Floor Area by Usage"), 10),
                   (("legend", "color", "Floor Area by Usage", ci_eui_avg.ref), 2)]), 9),
    ]), 76),
]))

D2 = Dash("2 When Energy Is Used", ("vert", [
    (header("When is energy used?",
            "Seasonal and daily rhythms. Values are relative (1.0 = typical), so meters with different units can be compared. "
            "Click a usage line to update the heatmap."), 9),
    (("horz", [(("sheet", "Seasonal Pattern"), 1)]), 44),
    (("horz", [
        (("vert", [(("sheet", "Weekly Load Heatmap"), 9),
                   (("legend", "color", "Weekly Load Heatmap", ci_li.ref), 2)]), 1),
        (("vert", [(("sheet", "Daily Load Shape"), 9),
                   (("legend", "color", "Daily Load Shape", ci_usage_lp.ref), 2)]), 1),
    ]), 47),
]))

D3 = Dash("3 What Drives Consumption", ("vert", [
    (header("What drives consumption?",
            "Weather drives heating and cooling meters; building use drives electricity intensity. "
            "Click a usage group in the box plot to filter the top-15 list."), 9),
    (("horz", [
        (("vert", [(("sheet", "Temperature Response"), 10),
                   (("legend", "color", "Temperature Response", ci_meter_sd.ref), 2)]), 1),
        (("sheet", "Intensity by Usage"), 1),
    ]), 52),
    (("horz", [
        (("sheet", "Top 15 Intensive Buildings"), 3),
        (("legend", "color", "Top 15 Intensive Buildings", ci_usage.ref), 1),
    ]), 39),
]))

D4 = Dash("4 Data Coverage", ("vert", [
    (header("Data coverage and quality",
            "Not every building has every meter, and some readings were removed during cleaning. "
            "Read the other dashboards with these gaps in mind."), 9),
    (("horz", [
        (("vert", [(("sheet", "Data Completeness"), 10),
                   (("legend", "color", "Data Completeness", ci_comp.ref), 2)]), 3),
        (("vert", [(("sheet", "Meter Coverage"), 6),
                   (("text", text_runs([
                       ("bold='true' fontsize='11' fontcolor='#1f3b57'", "Notes"),
                       (P, "- Electricity is the only meter present at almost every building."),
                       (P, "- Steam, hot water and chilled water units differ between sites, so absolute totals "
                           "are not compared across meters. Seasonal and load indices are used instead."),
                       (P, "- Intensity uses annualised electricity / floor area, only for buildings with "
                           ">= 100 m² and >= 50% data completeness."),
                       (P, "- Site Wolf's longitude was sign-corrected (+6.26 to -6.26, Dublin) for the map. "
                           "5 anonymised sites have no coordinates."),
                   ])), 5)]), 2),
    ]), 91),
]))

DASHBOARDS = [D1, D2, D3, D4]

STORY_NAME = "Building Energy Story"
STORY_POINTS = [
    ("1 Portfolio Overview", "1. The portfolio: 1,636 buildings, mostly education and offices"),
    ("2 When Energy Is Used", "2. Rhythms: heating meters peak in winter, cooling in summer, electricity follows occupancy"),
    ("3 What Drives Consumption", "3. Drivers: temperature for thermal loads, usage type for electricity intensity"),
    ("4 Data Coverage", "4. Caveats: coverage and completeness differ by site and meter"),
]


def story_xml() -> str:
    title_id, nav_id, flip_id, flow_id, root_id = (Ids.next() for _ in range(5))
    points = "\n".join(
        f"<story-point caption={a(cap)} captured-sheet={a(sheet)} id='{i + 1}' />" for i, (sheet, cap) in enumerate(STORY_POINTS))
    return f"""<dashboard name={a(STORY_NAME)} type='storyboard'>
  <style />
  <size maxheight='1040' maxwidth='1316' minheight='1040' minwidth='1316' />
  <datasources />
  <zones>
    <zone h='100000' id='{root_id}' type-v2='layout-basic' w='100000' x='0' y='0'>
      <zone h='100000' id='{flow_id}' param='vert' removable='false' type-v2='layout-flow' w='100000' x='0' y='0'>
        <zone h='4000' id='{title_id}' type-v2='title' w='100000' x='0' y='0' />
        <zone h='12000' id='{nav_id}' is-fixed='true' paired-zone-id='{flip_id}' removable='false' type-v2='flipboard-nav' w='100000' x='0' y='4000' />
        <zone h='84000' id='{flip_id}' paired-zone-id='{nav_id}' removable='false' type-v2='flipboard' w='100000' x='0' y='16000'>
          <flipboard active-id='1' nav-type='caption' show-nav-arrows='true'>
            <story-points>
{indent(points, 14)}
            </story-points>
          </flipboard>
        </zone>
      </zone>
    </zone>
  </zones>
  <simple-id uuid={a(gid())} />
</dashboard>"""


# --------------------------------------------------------------------------- actions & windows
def actions_xml() -> str:
    acts = [
        ("Filter by usage (overview)", "1 Portfolio Overview", "Floor Area by Usage", "Space Usage"),
        ("Filter heatmap by usage", "2 When Energy Is Used", "Daily Load Shape", "Space Usage"),
        ("Filter top 15 by usage group", "3 What Drives Consumption", "Intensity by Usage", "Usage Group"),
    ]
    out = []
    for i, (cap, dash, src, fld) in enumerate(acts, 1):
        out.append(f"""<action caption={a(cap)} name='[Action{i}]'>
  <activation auto-clear='true' type='on-select' />
  <source dashboard={a(dash)} type='sheet' worksheet={a(src)} />
  <command command='tsc:tsl-filter'>
    <param name='exclude' value={a(src)} />
    <param name='field-captions' value={a(fld)} />
    <param name='target' value={a(dash)} />
  </command>
</action>""")
    return "<actions>\n" + indent("\n".join(out), 2) + "\n</actions>"


WS_CARDS = """<cards>
  <edge name='left'>
    <strip size='160'>
      <card type='pages' />
      <card type='filters' />
      <card type='marks' />
    </strip>
  </edge>
  <edge name='top'>
    <strip size='2147483647'>
      <card type='columns' />
    </strip>
    <strip size='2147483647'>
      <card type='rows' />
    </strip>
    <strip size='31'>
      <card type='title' />
    </strip>
  </edge>
</cards>"""


def windows_xml() -> str:
    wins = []
    for sh in SHEETS:
        wins.append(f"<window class='worksheet' hidden='true' name={a(sh.name)}>\n{indent(WS_CARDS, 2)}\n"
                    f"  <simple-id uuid={a(gid())} />\n</window>")
    for d in DASHBOARDS:
        vps = "\n".join(f"  <viewpoint name={a(s)} />" for s in d.sheets())
        wins.append(f"<window class='dashboard' name={a(d.name)}>\n  <viewpoints>\n{indent(vps, 2)}\n  </viewpoints>\n"
                    f"  <active id='-1' />\n  <simple-id uuid={a(gid())} />\n</window>")
    wins.append(f"<window class='dashboard' maximized='true' name={a(STORY_NAME)}>\n  <viewpoints />\n"
                f"  <active id='-1' />\n  <simple-id uuid={a(gid())} />\n</window>")
    return "<windows source-height='30'>\n" + indent("\n".join(wins), 2) + "\n</windows>"


def workbook_xml() -> str:
    dss = "\n".join(datasource_xml(d) for d in DATASOURCES)
    sheets = "\n".join(sheet_xml(s) for s in SHEETS)
    dashes = "\n".join(d.xml() for d in DASHBOARDS) + "\n" + story_xml()
    return f"""<?xml version='1.0' encoding='utf-8' ?>
<!-- build 20242.24.0613.0835 -->
<workbook original-version='18.1' source-build='2024.2.0 (20242.24.0613.0835)' source-platform='win' version='18.1' xmlns:user='http://www.tableausoftware.com/xml/user'>
  <document-format-change-manifest>
    <ObjectModelEncapsulateLegacy />
    <ObjectModelTableType />
    <SchemaViewerObjectModel />
    <SheetIdentifierTracking />
    <WindowsPersistSimpleIdentifiers />
  </document-format-change-manifest>
  <preferences>
    <preference name='ui.encoding.shelf.height' value='24' />
    <preference name='ui.shelf.height' value='26' />
  </preferences>
  <datasources>
{indent(dss, 4)}
  </datasources>
  <mapsources>
    <mapsource name='Tableau' />
  </mapsources>
{indent(actions_xml(), 2)}
  <worksheets>
{indent(sheets, 4)}
  </worksheets>
  <dashboards>
{indent(dashes, 4)}
  </dashboards>
{indent(windows_xml(), 2)}
</workbook>
"""


def main() -> None:
    xml = workbook_xml()
    OUT_TWB.write_text(xml, encoding="utf-8")
    with zipfile.ZipFile(OUT_TWBX, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("BuildingEnergy.twb", xml)
        for ds in DATASOURCES:
            z.write(DATA_DIR / ds.filename, f"{PKG_DATA_DIR}/{ds.filename}")
    print(f"wrote {OUT_TWB.name} and {OUT_TWBX.name} ({OUT_TWBX.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
