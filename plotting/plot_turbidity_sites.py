#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import numpy as np
import pandas as pd
from pandas import DataFrame
from geopandas import GeoDataFrame
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import seaborn as sns
import data.hydrologic_events as events
import data.catchment_attributes as attrs
import data.input as input_data
import utils.plotting as pg


# # Load data
# 

# In[2]:


site_gdf: GeoDataFrame = events.selected_sub_sites()
turb_df: DataFrame = attrs.turbidity_stats()
median_turb = turb_df["median_turbidity"].to_frame()
state_gdf: GeoDataFrame = input_data.state_boundaries()
catch_types: DataFrame = attrs.catchment_types().to_frame(name="catchment_type")
site_gdf = site_gdf.merge(
    catch_types, left_on="site_no", right_index=True, how="inner"
).merge(median_turb, left_on="site_no", right_index=True, how="inner")
print(f"Number of sites: {len(site_gdf)}")
site_gdf["x"] = site_gdf.geometry.x
site_gdf["y"] = site_gdf.geometry.y


# ## Split the average turbidity into equal quantiles
# 

# In[3]:


value_counts: dict[str, int] = site_gdf.catchment_type.value_counts().to_dict()
hue_order: list[str] = ["undeveloped", "urban", "mixed", "agricultural"]
plt.rcParams["font.family"] = "Cabin"
plt.rcParams["legend.fontsize"] = 12
plt.rcParams["legend.title_fontsize"] = 12


# In[4]:


# cuts = site_gdf["median_turbidity"].quantile([1 / 3, 2 / 3])
cuts = [2.5, 10]
bins = [-np.inf] + cuts + [np.inf]
groups = pd.cut(
    site_gdf["median_turbidity"],
    bins=bins,
    include_lowest=True,
)
site_gdf["bin"] = groups
size_order = sorted(groups.unique().tolist())


# In[5]:


size_order[0]


# In[6]:


fig: Figure = plt.figure()
ax: Axes = fig.gca()
state_gdf.plot(ax=ax, edgecolor="black", linewidth=0.75, color="none")
fig.set_dpi(400)
ax.xaxis.set_visible(False)
ax.yaxis.set_visible(False)
ax.spines[:].set_visible(False)

size_map: dict = {size_order[0]: 5, size_order[1]: 15, size_order[2]: 40}
sns.scatterplot(
    data=site_gdf,
    x="x",
    y="y",
    hue="catchment_type",
    linewidth=0.5,
    edgecolor="black",
    palette=pg.get_palette(),
    size="bin",
    sizes=size_map,
    size_order=size_order,
    alpha=0.75,
    hue_order=hue_order,
)
handles, labels = ax.get_legend_handles_labels()
catch_type_handles: list = handles[1:5]
catch_type_labels: list = labels[1:5]
new_catch_type_labels: list[str] = [
    f"{catch_type.capitalize()} ({value_counts[catch_type]})"
    for catch_type in catch_type_labels
]

size_handles: list = handles[6:]
size_labels: list = labels[6:]
new_size_labels: list[str] = ["≤ 2.5 ", "2.5 < T ≤ 10", "> 10"]


ax.get_legend().remove()  # type: ignore

ax.legend(
    catch_type_handles,
    new_catch_type_labels,
    loc="upper center",
    ncols=1,
    # bbox_to_anchor=(0.5, 1.15),
    bbox_to_anchor=(0.925, 0.34),
    frameon=True,
    labelspacing=0.1,
    columnspacing=0.1,
    edgecolor="black",
    framealpha=1.0,
    borderpad=0.1,
    handletextpad=0.5,
)
fig.legend(
    size_handles,
    new_size_labels,
    loc="upper center",
    title="Median turbidity (FNU)",
    frameon=True,
    bbox_to_anchor=(0.275, 0.378),
    labelspacing=0.1,
    columnspacing=0.1,
    edgecolor="black",
    framealpha=1.0,
    borderpad=0.1,
    handletextpad=0.5,
)

fig.set_figwidth(7)

ax.set_title("USGS Gage Locations (481)", loc="left")


output_dir: str = "/home/andrew/Documents/Research/Projects/Turbidity-Events/figures"
# fig.savefig(
#     os.path.join(output_dir, "gage_locations", "site_locations.svg"),
#     bbox_inches="tight",
# )
# fig.savefig(
#     os.path.join(output_dir, "gage_locations", "site_locations.png"),
#     dpi=400,
#     bbox_inches="tight",
# )


# In[7]:


(median_turb == 1.0).sum()

