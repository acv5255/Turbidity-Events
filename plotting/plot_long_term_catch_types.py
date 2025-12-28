#!/usr/bin/env python
# coding: utf-8

# # Plot long-term differences in turbidity
# 

# In[1]:


from typing import TypedDict, Final
import os

import data.hydrologic_events as events
import data.catchment_attributes as attrs
import utils.plotting as pg
from pandas import DataFrame
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import seaborn as sns


# In[2]:


OUTPUT_DIR: Final[str] = (
    "/home/andrew/Documents/Research/Projects/Turbidity-Events/figures/turb_statistics"
)
OUTPUT_FILE_NAME: Final[str] = os.path.join(OUTPUT_DIR, "turb_catch_type_stats.svg")
OUTPUT_FILE_NAME_2: Final[str] = os.path.join(OUTPUT_DIR, "turb_catch_type_stats.png")
HUE_ORDER: Final[list[str]] = ["undeveloped", "urban", "mixed", "agricultural"]
print(f"Saving to {OUTPUT_FILE_NAME}")


# In[3]:


site_nos: list[str] = events.selected_sub_site_nos()
catch_types = attrs.catchment_types()
turb_df: DataFrame = attrs.turbidity_stats().merge(
    catch_types.to_frame("catchment_type"),
    left_index=True,
    right_index=True,
    how="inner",
)
data_df = turb_df.loc[turb_df.index.isin(site_nos)]


# In[4]:


pg.set_rc_params()
fig: Figure
axs: tuple[Axes, Axes]
fig, axs = plt.subplots(ncols=2, nrows=1)
sns.boxplot(
    data=data_df,
    x="catchment_type",
    y="median_turbidity",
    hue="catchment_type",
    palette=pg.get_palette(),
    ax=axs[0],
    whis=100,
    order=HUE_ORDER,
    hue_order=HUE_ORDER,
    linecolor="black",
    legend=True,
)

axs[0].set_yscale("symlog")
axs[0].set_ylim(0, axs[0].get_ylim()[1])

sns.boxplot(
    data=data_df,
    x="catchment_type",
    y="diff_1_99",
    hue="catchment_type",
    palette=pg.get_palette(),
    ax=axs[1],
    whis=100,
    order=HUE_ORDER,
    hue_order=HUE_ORDER,
    linecolor="black",
    legend=False,
)
axs[1].set_yscale("log")
axs[0].set_ylim(-0.05, axs[0].get_ylim()[1])

axs[0].set_ylabel("Median turbidity (FNU)", size=16)
axs[1].set_ylabel("Turbidity range (FNU)", size=16)
axs[0].set_xlabel("")
axs[1].set_xlabel("")

# axs[0].set_xticklabels(map(str.capitalize, HUE_ORDER), size=12)
# axs[1].set_xticklabels(map(str.capitalize, HUE_ORDER), size=12)
axs[0].set_xticklabels([])
axs[1].set_xticklabels([])
axs[0].xaxis.set_tick_params(which="both", length=0)
axs[1].xaxis.set_tick_params(which="both", length=0)

handles, labels = axs[0].get_legend_handles_labels()
new_labels: list[str] = [lbl.capitalize() for lbl in labels]
axs[0].get_legend().remove()  # type: ignore
axs[0].spines[:].set_visible(False)
axs[1].spines[:].set_visible(False)
fig.legend(
    handles=handles,
    labels=new_labels,
    loc="upper center",
    ncols=4,
    bbox_to_anchor=(0.5, 0.075),
    frameon=False,
    labelspacing=0.1,
    columnspacing=0.25,
)

fig.set_figwidth(7)
fig.set_figheight(3)
fig.tight_layout()

lbl_y: float = 0.975

fontdict = dict(fontsize=16, weight="bold")
fig.text(0.0, lbl_y, s="(a)", fontdict=fontdict)
fig.text(0.5, lbl_y, s="(b)", fontdict=fontdict)
os.makedirs(OUTPUT_DIR, exist_ok=True)
fig.savefig(OUTPUT_FILE_NAME, bbox_inches="tight")
fig.savefig(OUTPUT_FILE_NAME_2, bbox_inches="tight")


plt.show()

