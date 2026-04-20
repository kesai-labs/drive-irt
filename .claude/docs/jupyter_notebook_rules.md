# Jupyter notebook rules

- Always start with a markdown cell explaining the experiment design: what question the notebook answers, what data it uses, and what the approach is.
- Simple, pipeline-style coding. Assume data is always complete and minimize exceptions handling.
- Always use data loaders in `alpasim_metric/datasets` and their configs in `alpasim_metric/configs/datasets` instead of loading data from the raw files.
- When plotting, do not include variables. Make the titles, axis labels, etc. independent from variables. Never hard code variables!
