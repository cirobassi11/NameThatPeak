# NameThatPeak

Identifying the mountains visible in a photograph is a common need for hikers and photographers, but it usually requires expert knowledge of the area or tedious manual comparison with maps. Existing apps rely mainly on the phone's compass and GPS, which are often inaccurate, so the labels can be misplaced.

This project proposes a system that recognizes the visible peaks in a mountain photo and overlays their names on the image. Starting from the camera position, a synthetic 360° skyline is rendered from a Digital Elevation Model. Then, the mountain/sky boundary is extracted from the photo with edge detection. The two skylines are treated as 1D signals and aligned, estimating the camera orientation. Peaks from OpenStreetMap are then projected into the image and labelled.

## Getting started

Requires Python 3.11 or newer.

1. Clone the repository:

   ```bash
   git clone https://github.com/cirobassi11/NameThatPeak.git
   cd NameThatPeak
   ```

2. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Download the elevation data (Copernicus GLO-30, about 600 MB, no account needed). These 15 tiles cover the Dolomites and the surrounding area (45–48° N, 9–14° E):

   ```bash
   mkdir -p data/dem
   for lat in 45 46 47; do
     for lon in 009 010 011 012 013; do
       name=Copernicus_DSM_COG_10_N${lat}_00_E${lon}_00_DEM
       curl --fail -o data/dem/$name.tif https://copernicus-dem-30m.s3.amazonaws.com/$name/$name.tif
     done
   done
   ```

      Source: [Copernicus DEM on AWS](https://registry.opendata.aws/copernicus-dem/).

   To use the app in another area:
   - change the latitudes and longitudes in the commands above;
   - set the same area in `PEAKS_AREA_DEG` in `config.py`, as south, west, north, east. Each tile covers one degree, so tiles 45–47 and 9–13 give `(45, 9, 48, 14)`;
   - delete `data/peaks.json`, if it exists.

   The peaks (names and elevations) are downloaded automatically from [OpenStreetMap](https://www.openstreetmap.org/copyright) the first time they are needed.

5. Download the sky segmentation network (U²-Net, 176 MB, no account needed). It finds the sky in the photo:

   ```bash
   mkdir -p data/models
   curl -L --fail -o data/models/skyseg.onnx https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx
   ```

   Source: [skyseg on Hugging Face](https://huggingface.co/JianyuanWang/skyseg).

6. Start the application:

   ```bash
   streamlit run app.py
   ```

   It opens in the browser at http://localhost:8501.