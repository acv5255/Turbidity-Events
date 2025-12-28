import os

DATA_DIR = "data"
INPUT_DIR = os.path.join(DATA_DIR, "input")
RAW_TURB_DISCHARGE_DIR = "data/raw_turb_discharge_data"
RAW_TURB_DISCHARGE_SITE_DIR = os.path.join(RAW_TURB_DISCHARGE_DIR, "raw_site_data")
RAW_TURB_DISCHARGE_FORMATTED_DIR = os.path.join(
    RAW_TURB_DISCHARGE_DIR, "formatted_sites"
)


# ==== Rules ==== #
RAW_SITES_GEOPACKAGE = os.path.join(RAW_TURB_DISCHARGE_DIR, "sites.gpkg")


rule download_turb_discharge_data:
    output:
        directory(RAW_TURB_DISCHARGE_SITE_DIR),
        RAW_SITES_GEOPACKAGE,
    shell:
        "python scripts/download_turb_discharge_data.py"


rule format_raw_turb_discharge_data:
    input:
        RAW_SITES_GEOPACKAGE,
    output:
        directory(RAW_TURB_DISCHARGE_FORMATTED_DIR),
    shell:
        "python scripts/format_raw_turb_discharge_data.py"


HOURLY_DIR = os.path.join(DATA_DIR, "hourly_turb_discharge")
HOURLY_TURB_DISCHARGE_DIR = os.path.join(HOURLY_DIR, "site_data")
HOURLY_TURB_DESCRIPTION_CSV = os.path.join(HOURLY_DIR, "data_description.csv")


rule aggregate_turb_discharge_hourly:
    output:
        directory(HOURLY_TURB_DISCHARGE_DIR),
        HOURLY_TURB_DESCRIPTION_CSV,
    shell:
        "python scripts/aggregate_turb_discharge_hourly.py"


CATCHMENT_ATTRIBUTES_DIR = os.path.join(DATA_DIR, "catchment_attributes")
CATCHMENT_ATTRIBUTES_FILE = os.path.join(
    CATCHMENT_ATTRIBUTES_DIR, "catchment_attributes.csv"
)
CATCHMENT_POLYGONS_FILE = os.path.join(
    CATCHMENT_ATTRIBUTES_DIR, "catchment_polygons.gpkg"
)
COMID_METRICS_GPKG = os.path.join(CATCHMENT_ATTRIBUTES_DIR, "site_comid_locations.gpkg")
ATTRIBUTE_DESCRIPTION_FILE = os.path.join(
    CATCHMENT_ATTRIBUTES_DIR, "attribute_descriptions.csv"
)


rule download_catchment_attributes:
    output:
        CATCHMENT_ATTRIBUTES_FILE,
        CATCHMENT_POLYGONS_FILE,
        COMID_METRICS_GPKG,
        ATTRIBUTE_DESCRIPTION_FILE,
    shell:
        "python scripts/download_catchment_attributes.py"


HOURLY_PRECIP_DIR = os.path.join(DATA_DIR, "hourly_precipitation_data")
HOURLY_PRECIP_ZIPPED_DIR = os.path.join(HOURLY_PRECIP_DIR, "zipped_data")
HOURLY_PRECIP_CHECKPOINT_FILE = os.path.join(HOURLY_PRECIP_DIR, "checkpoint.txt")


rule download_hourly_precipitation_data:
    output:
        HOURLY_PRECIP_CHECKPOINT_FILE,
    shell:
        "python scripts/download_hourly_precipitation_data.py"


rule unzip_compressed_precip_files:
    shell:
        "python scripts/unzip_compressed_precip_files.py"


WATERSHED_MASKS_FILE = os.path.join(HOURLY_PRECIP_DIR, "watershed_masks.nc")


rule construct_watershed_masks:
    output:
        WATERSHED_MASKS_FILE,
    shell:
        "python scripts/construct_watershed_masks.py"


BASIN_AVG_PRECIP_FILE = os.path.join(HOURLY_PRECIP_DIR, "basin_avg_precip.csv")


rule calculate_basin_averaged_precipitation:
    input:
        WATERSHED_MASKS_FILE,
    output:
        BASIN_AVG_PRECIP_FILE,
    shell:
        "python scripts/calculate_basin_averaged_precipitation.py"


RELEVENT_ATTRIBUTE_NAMES = os.path.join(
    CATCHMENT_ATTRIBUTES_DIR, "relevant_attributes.txt"
)
RELEVENT_ATTRIBUTES_FILE = os.path.join(
    CATCHMENT_ATTRIBUTES_DIR, "relevant_attributes.csv"
)


rule select_relevant_attributes:
    input:
        RELEVENT_ATTRIBUTE_NAMES,
        ATTRIBUTE_DESCRIPTION_FILE,
        CATCHMENT_ATTRIBUTES_FILE,
    output:
        RELEVENT_ATTRIBUTES_FILE,
    shell:
        "python scripts/select_relevant_attributes.py"


TURB_DISCHARGE_PPT_FILE = os.path.join(HOURLY_DIR, "combined_data.csv")
TURB_DISCHARGE_COMPONENTS_DIR = os.path.join(DATA_DIR, "turb_discharge_components")
TURB_DISCHARGE_COMPONENTS_SITE_DIR = os.path.join(
    TURB_DISCHARGE_COMPONENTS_DIR, "site_data"
)


rule merge_turb_discharge_precip:
    input:
        BASIN_AVG_PRECIP_FILE,
    output:
        TURB_DISCHARGE_PPT_FILE,
    shell:
        "python scripts/merge_turb_discharge_precip.py"


DISCHARGE_STATS_FILE = os.path.join(CATCHMENT_ATTRIBUTES_DIR, "discharge_stats.csv")


rule calculate_discharge_statistics:
    input:
        TURB_DISCHARGE_PPT_FILE,
    output:
        DISCHARGE_STATS_FILE,
    shell:
        "python scripts/calculate_discharge_statistics.py"


rule calculate_discharge_components:
    input:
        HOURLY_TURB_DESCRIPTION_CSV,
        TURB_DISCHARGE_PPT_FILE,
    output:
        directory(TURB_DISCHARGE_COMPONENTS_SITE_DIR),
    shell:
        "python scripts/calculate_discharge_components.py"


EVENT_METRICS_DIR = os.path.join(DATA_DIR, "hydrologic_events")
EVENT_METRICS_SITE_DIR = os.path.join(EVENT_METRICS_DIR, "site_data")
FULL_EVENT_METRICS_FILE = os.path.join(EVENT_METRICS_DIR, "all_events_metrics.csv")
QUANTIFIED_EVENTS_FILE = os.path.join(EVENT_METRICS_DIR, "quantified_events.csv")


rule calculate_event_metrics:
    input:
        TURB_DISCHARGE_PPT_FILE,
    output:
        directory(EVENT_METRICS_SITE_DIR),
        FULL_EVENT_METRICS_FILE,
        QUANTIFIED_EVENTS_FILE,
    shell:
        "python scripts/calculate_event_metrics.py"


SELECTED_EVENTS_FILE = os.path.join(EVENT_METRICS_DIR, "selected_event_metrics.csv")
SELECTED_SITES_FILE = os.path.join(EVENT_METRICS_DIR, "selected_sub_sites.gpkg")


rule select_event_subset:
    input:
        FULL_EVENT_METRICS_FILE,
        RAW_SITES_GEOPACKAGE,
    output:
        SELECTED_EVENTS_FILE,
        SELECTED_SITES_FILE,
    shell:
        "python scripts/select_event_subset.py"


TURB_EVENTS_MODEL_DIR = os.path.join(DATA_DIR, "turb_events_models")
ALL_TURB_INCREASE_PICKLE_FILE = os.path.join(
    TURB_EVENTS_MODEL_DIR, "all_turb_increase.pickle"
)
ALL_MAX_TURB_PICKLE_FILE = os.path.join(TURB_EVENTS_MODEL_DIR, "all_max_turb.pickle")
URBAN_TURB_INCREASE_PICKLE_FILE = os.path.join(
    TURB_EVENTS_MODEL_DIR, "urban_turb_increase.pickle"
)
URBAN_MAX_TURB_PICKLE_FILE = os.path.join(
    TURB_EVENTS_MODEL_DIR, "urban_max_turb.pickle"
)
MIXED_TURB_INCREASE_PICKLE_FILE = os.path.join(
    TURB_EVENTS_MODEL_DIR, "mixed_turb_increase.pickle"
)
MIXED_MAX_TURB_PICKLE_FILE = os.path.join(
    TURB_EVENTS_MODEL_DIR, "mixed_max_turb.pickle"
)
AGRICULTURAL_TURB_INCREASE_PICKLE_FILE = os.path.join(
    TURB_EVENTS_MODEL_DIR, "agricultural_turb_increase.pickle"
)
AGRICULTURAL_MAX_TURB_PICKLE_FILE = os.path.join(
    TURB_EVENTS_MODEL_DIR, "agricultural_max_turb.pickle"
)
UNDEVELOPED_TURB_INCREASE_PICKLE_FILE = os.path.join(
    TURB_EVENTS_MODEL_DIR, "undeveloped_turb_increase.pickle"
)
UNDEVELOPED_MAX_TURB_PICKLE_FILE = os.path.join(
    TURB_EVENTS_MODEL_DIR, "undeveloped_max_turb.pickle"
)


rule train_xgb_models:
    input:
        SELECTED_EVENTS_FILE,
        RELEVENT_ATTRIBUTES_FILE,
    # output:
    # ALL_TURB_INCREASE_PICKLE_FILE,
    # ALL_MAX_TURB_PICKLE_FILE,
    # URBAN_TURB_INCREASE_PICKLE_FILE,
    # URBAN_MAX_TURB_PICKLE_FILE,
    # MIXED_TURB_INCREASE_PICKLE_FILE,
    # MIXED_MAX_TURB_PICKLE_FILE,
    # AGRICULTURAL_TURB_INCREASE_PICKLE_FILE,
    # AGRICULTURAL_MAX_TURB_PICKLE_FILE,
    # UNDEVELOPED_TURB_INCREASE_PICKLE_FILE,
    # UNDEVELOPED_MAX_TURB_PICKLE_FILE,
    shell:
        "python scripts/train_xgb_models.py"


SHAP_DIR = os.path.join(DATA_DIR, "shap_results")
ALL_MAX_TURB_SHAP_FILE = os.path.join(SHAP_DIR, "all_max_turb.pickle")
ALL_TURB_INCREASE_SHAP_FILE = os.path.join(SHAP_DIR, "all_turb_increase.pickle")
URBAN_MAX_TURB_SHAP_FILE = os.path.join(SHAP_DIR, "urban_max_turb.pickle")
URBAN_TURB_INCREASE_SHAP_FILE = os.path.join(SHAP_DIR, "urban_turb_increase.pickle")
MIXED_MAX_TURB_SHAP_FILE = os.path.join(SHAP_DIR, "mixed_max_turb.pickle")
MIXED_TURB_INCREASE_SHAP_FILE = os.path.join(SHAP_DIR, "mixed_turb_increase.pickle")
AGRICULTURAL_MAX_TURB_SHAP_FILE = os.path.join(SHAP_DIR, "agricultural_max_turb.pickle")
AGRICULTURAL_TURB_INCREASE_SHAP_FILE = os.path.join(
    SHAP_DIR, "agricultural_turb_increase.pickle"
)
UNDEVELOPED_MAX_TURB_SHAP_FILE = os.path.join(SHAP_DIR, "undeveloped_max_turb.pickle")
UNDEVELOPED_TURB_INCREASE_SHAP_FILE = os.path.join(
    SHAP_DIR, "undeveloped_turb_increase.pickle"
)


rule calculate_shap_values:
    input:
        ALL_MAX_TURB_PICKLE_FILE,
        ALL_TURB_INCREASE_PICKLE_FILE,
        URBAN_MAX_TURB_PICKLE_FILE,
        URBAN_TURB_INCREASE_PICKLE_FILE,
        MIXED_MAX_TURB_PICKLE_FILE,
        MIXED_TURB_INCREASE_PICKLE_FILE,
        AGRICULTURAL_MAX_TURB_PICKLE_FILE,
        AGRICULTURAL_TURB_INCREASE_PICKLE_FILE,
        UNDEVELOPED_MAX_TURB_PICKLE_FILE,
        UNDEVELOPED_TURB_INCREASE_PICKLE_FILE,
    output:
        ALL_MAX_TURB_SHAP_FILE,
        ALL_TURB_INCREASE_SHAP_FILE,
        URBAN_MAX_TURB_SHAP_FILE,
        URBAN_TURB_INCREASE_SHAP_FILE,
        MIXED_MAX_TURB_SHAP_FILE,
        MIXED_TURB_INCREASE_SHAP_FILE,
        AGRICULTURAL_MAX_TURB_SHAP_FILE,
        AGRICULTURAL_TURB_INCREASE_SHAP_FILE,
        UNDEVELOPED_MAX_TURB_SHAP_FILE,
        UNDEVELOPED_TURB_INCREASE_SHAP_FILE,
    shell:
        "python scripts/calculate_shap_values.py"


CATCHMENT_TYPE_FILE = os.path.join(CATCHMENT_ATTRIBUTES_DIR, "catchment_types.csv")


rule calculate_catchment_types:
    input:
        CATCHMENT_ATTRIBUTES_FILE,
    output:
        CATCHMENT_TYPE_FILE,
    shell:
        "python scripts/calculate_catchment_types.py"


TURBIDITY_STATS_FILE = os.path.join(CATCHMENT_ATTRIBUTES_DIR, "turbidity_stats.csv")


rule calculate_turb_stats:
    output:
        TURBIDITY_STATS_FILE,
    shell:
        "python scripts/calculate_turb_stats.py"


TURB_STATS_MODEL_DIR = os.path.join(DATA_DIR, "turb_stat_modeling")
TURB_MEAN_PICKLE_FILE = os.path.join(TURB_STATS_MODEL_DIR, "mean_turb.pickle")
TURB_MEDIAN_PICKLE_FILE = os.path.join(TURB_STATS_MODEL_DIR, "median_turb.pickle")
TURB_STD_PICKLE_FILE = os.path.join(TURB_STATS_MODEL_DIR, "turb_std.pickle")
TURB_IQR_PICKLE_FILE = os.path.join(TURB_STATS_MODEL_DIR, "turb_iqr.pickle")


rule calculate_turb_stats_models:
    input:
        TURBIDITY_STATS_FILE,
        CATCHMENT_ATTRIBUTES_FILE,
    output:
        TURB_MEAN_PICKLE_FILE,
        TURB_MEDIAN_PICKLE_FILE,
        TURB_STD_PICKLE_FILE,
        TURB_IQR_PICKLE_FILE,
    shell:
        "python scripts/calculate_turb_stats_models.py"


CQ_PARAM_FILE = os.path.join(CATCHMENT_ATTRIBUTES_DIR, "cq_parameters.csv")


rule calculate_cq_values:
    input:
        SELECTED_SITES_FILE,
    output:
        CQ_PARAM_FILE,
    shell:
        "python scripts/calculate_cq_values.py"


SHAP_SUMMARY_FILE: str = os.path.join(TURB_EVENTS_MODEL_DIR, "shap_summary.csv")


rule summarize_shap_results:
    # input:
    # ALL_TURB_INCREASE_PICKLE_FILE,
    # URBAN_TURB_INCREASE_PICKLE_FILE,
    # MIXED_TURB_INCREASE_PICKLE_FILE,
    # AGRICULTURAL_TURB_INCREASE_PICKLE_FILE,
    # UNDEVELOPED_TURB_INCREASE_PICKLE_FILE,
    output:
        SHAP_SUMMARY_FILE,
    shell:
        "python scripts/summarize_shap_results.py"


# =============== #


# ==== Plotting ==== #
rule plot_gage_locations:
    input:
        SELECTED_SITES_FILE,
        TURBIDITY_STATS_FILE,
    shell:
        # "python plotting/plot_gage_locations.py"
        "jupyter nbconvert --to script --execute plotting/plot_turbidity_sites.ipynb"


rule plot_event_metrics_kde:
    input:
        SELECTED_EVENTS_FILE,
        CATCHMENT_TYPE_FILE,
        TURBIDITY_STATS_FILE,
    shell:
        "python plotting/plot_event_metrics_kde.py"


rule plot_event_metrics_boxplot:
    input:
        SELECTED_EVENTS_FILE,
        CATCHMENT_TYPE_FILE,
        TURBIDITY_STATS_FILE,
    shell:
        "python plotting/plot_event_metrics_boxplot.py"


rule plot_long_term_catch_types:
    input:
        SELECTED_EVENTS_FILE,
        CATCHMENT_TYPE_FILE,
        TURBIDITY_STATS_FILE,
    shell:
        "jupyter nbconvert --to script --execute plotting/plot_long_term_catch_types.ipynb"


rule plot_budyko_turb_stats:
    input:
        TURBIDITY_STATS_FILE,
        RELEVENT_ATTRIBUTES_FILE,
    shell:
        "python plotting/plot_budyko_turb_stats.py"


rule plot_ternary_turb_stats:
    input:
        RELEVENT_ATTRIBUTES_FILE,
        TURBIDITY_STATS_FILE,
    shell:
        "python plotting/plot_ternary_turb_stats.py"


rule plot_land_use_rolling_average_figures:
    input:
        RELEVENT_ATTRIBUTES_FILE,
        TURBIDITY_STATS_FILE,
    shell:
        "python plotting/plot_land_use_rolling_average_figures.py"


rule plot_turb_stats_distributions:
    input:
        CATCHMENT_TYPE_FILE,
        TURBIDITY_STATS_FILE,
    shell:
        "python plotting/plot_turb_stats_distributions.py"


rule plot_shap_results:
    input:
        ALL_TURB_INCREASE_PICKLE_FILE,
        URBAN_TURB_INCREASE_PICKLE_FILE,
        MIXED_TURB_INCREASE_PICKLE_FILE,
        AGRICULTURAL_TURB_INCREASE_PICKLE_FILE,
        UNDEVELOPED_TURB_INCREASE_PICKLE_FILE,
    shell:
        "python plotting/plot_shap_results.py"


rule plot_turb_stats_maps:
    input:
        SELECTED_SITES_FILE,
        TURBIDITY_STATS_FILE,
    shell:
        "python plotting/plot_turb_stats_maps.py"


rule plot_turb_distribution_comparisons:
    input:
        SELECTED_SITES_FILE,
    shell:
        "python plotting/plot_turb_distribution_comparisons.py"


rule plot_median_range:
    input:
        SELECTED_SITES_FILE,
        TURBIDITY_STATS_FILE,
    shell:
        "python plotting/plot_median_range.py"


# ================== #
