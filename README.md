# Atlas Integrated Scoring

Unzip the package and open its folder in VS Code. Use the terminal in your selected Python environment to install the dependencies and run the app.

```bash
python -m pip install -r requirements.txt
python -m streamlit run atlas_streamlit_app.py
```

- The two icons at the upper left of each map open the basemap and NHD controls. Layer settings apply across maps.
- Under **Risk → Species**, check one species to see its scores or two species to see their weighted mean and preliminary tiers. Bull trout has weight 2. Chinook and steelhead each have weight 1.
- **Download scoring input CSVs (ZIP)** is visible above **How scores are calculated** and inside it. The archive contains the five CSVs used for the current scoring run.
- **Download the Atlas scoring overview (XLSX)** is directly below **Inputs** inside **How scores are calculated**.
- To recompute after updating an input, run all cells in `atlas_integrated_scoring.ipynb` from the project directory. The notebook publishes the scoring outputs and input ZIP together.

The stream toggle uses [USGS cached hydrography](https://basemap.nationalmap.gov/arcgis/rest/services/USGSHydroCached/MapServer) and local GNIS labels from [NHD flowlines](https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/6). If the local reference file is missing or unreadable, the app uses the USGS hydrography tiles, which include stream names at applicable scales. Esri Light Gray and USGS National Map are available by default. Set `CARTO_BASEMAP_KEY` to add CARTO Positron with a key intended for browser use.
