<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/header-dark.png">
  <img src="docs/img/header-light.png" alt="Playbook 04 bonus, a companion to Chapter 4 of Data Engineering for Multimodal AI. Build: video similarity search. Data: video and images." width="100%">
</picture>

# Playbook 04 bonus: Find similar cooking videos with vector search
**How to turn video into embeddings and search them.** Bonus for the [Chapter 4 playbook](https://github.com/Data-Engineering-for-Multimodal-AI/playbook-04-multimodal-ingestion-pipeline) of [*Data Engineering for Multimodal AI*](https://oreil.ly/data-engineering-multimodal) (O'Reilly, 2026). Not printed in the book.

[![Tests](https://github.com/Data-Engineering-for-Multimodal-AI/playbook-04-bonus-multimodal-vector-similarity/actions/workflows/smoke.yml/badge.svg?branch=master)](https://github.com/Data-Engineering-for-Multimodal-AI/playbook-04-bonus-multimodal-vector-similarity/actions/workflows/smoke.yml)
![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-1f1a19?labelColor=6b6361)
[![License: MIT](https://img.shields.io/badge/license-MIT-1f1a19?labelColor=6b6361)](LICENSE)
[![Open in GitHub Codespaces](https://img.shields.io/badge/Open%20in-Codespaces-b4422e?logo=github&labelColor=6b6361)](https://codespaces.new/Data-Engineering-for-Multimodal-AI/playbook-04-bonus-multimodal-vector-similarity?quickstart=1)

To find cooking videos that look alike, you first have to turn each video into numbers you can compare. In this repo, we explore this with ByteEats' food preparation videos. Follow along to extract features from the videos, store them as vectors and search for the closest matches.

**The problem.** Video can't be searched as it is; it has to become numbers first.

**What you'll work with.** You'll extract features from video frames, store them as vector embeddings, and run a similarity search over them.

> The original steps are under [Run it the way the book does](#run-it-the-way-the-book-does) and still work as shown. Want the code as it was when the book was published? Use the `first-edition` tag. This branch is the 2026 maintenance update; see [Differences from the first edition](#differences-from-the-first-edition).

## Run it

You need [uv](https://docs.astral.sh/uv/) and `make`. No Docker, no GPU, no API keys; the first run downloads the ResNet-18 weights (about 45 MB). Or open the repo in a GitHub Codespace, where uv and `make` are ready. On Windows without `make`, use a Codespace or the original steps below.

**1. Get the code.** The clone is about 131 MB, including the 32 sample videos.

```bash
git clone https://github.com/Data-Engineering-for-Multimodal-AI/playbook-04-bonus-multimodal-vector-similarity.git
cd playbook-04-bonus-multimodal-vector-similarity
```

**2. Embed the videos and photos.** Installs the locked dependencies (`uv sync`), turns the 32 videos and 7 reference photos into 512-number vectors with ResNet-18 (`python src/embeddings/generator.py`, which `./run_pipeline.sh --generate-embeddings` runs), then runs `python analyze_embeddings.py` and `python test_similarity_search.py`. On a Mac this took 2 min 41 s, most of it the videos.

```bash
make run
```

You should see, among the analysis output:

```
Processed 32 videos and 7 images
Found 32 video embeddings and 7 image embeddings
Tuna_Lover:
  1. download (15): 0.7764
  2. download (12): 0.7535
All tests completed successfully!
```

These are cosine similarities between each reference photo and each video (1.0 means identical). The vectors are in `data/embeddings/`.

**3. Start the API and the dashboard.** Starts the similarity search API on port 8085 (`python src/api/main.py`) and the dashboard on port 8095 (`python src/api/dashboard.py`). Leave it running. On a Mac the API answered after 14 s.

```bash
make serve
```

You should see `API initialized with 39 embeddings` and `Dash is running on http://127.0.0.1:8095/`. Open http://localhost:8095 for the dashboard and http://localhost:8085/docs for the API.

**4. Search.** In a second terminal. The videos and photos closest to one video, through `GET /api/similar/{id}`:

```bash
make similar ID="download (25)"
```

```
GET /api/similar/download%20%2825%29?k=5
  1. download (25)        video  L2 distance 0.0000  similarity_score 1.0000
  2. download (12)        video  L2 distance 0.2326  similarity_score 0.8113
  3. download (13)        video  L2 distance 0.2501  similarity_score 0.7999
  4. download (24)        video  L2 distance 0.2711  similarity_score 0.7867
  5. download (1)         video  L2 distance 0.2714  similarity_score 0.7865
```

The video finds itself first. Here `similarity_score` is 1 / (1 + L2 distance), a different scale from the cosine scores in step 2. Now ask for a photo's neighbors:

```bash
make similar ID=Miso_Chicken
```

```
  1. Miso_Chicken         image  L2 distance 0.0000  similarity_score 1.0000
  2. House_Salmon         image  L2 distance 0.2187  similarity_score 0.8206
  3. Tuna_Lover           image  L2 distance 0.2293  similarity_score 0.8135
  4. Crispy_Shoyu         image  L2 distance 0.2368  similarity_score 0.8086
  5. Miso_Salmon          image  L2 distance 0.2442  similarity_score 0.8037
```

All five are photos: the index holds videos and photos together, and photos are closer to each other than to any video.

**5. Check a video against a reference photo.** `POST /api/quality/check` compares 8 frames of the video with the photo and passes it if the best frame reaches the threshold (the guide's first example):

```bash
make quality VIDEO="download (25)" IMAGE=Salmon_Edamame.jpg THRESHOLD=0.8
```

```
POST /api/quality/check {"video_id": "download (25)", "reference_image": "Salmon_Edamame.jpg", "threshold": 0.8}
  download (25) vs Salmon_Edamame.jpg: best frame 0.7753, threshold 0.8 -> FAILED (Needs review), 3.0 s
```

In CI on Linux the same check scores 0.7773.

Try `THRESHOLD=0.75`, another photo from `data/images/`, or the dashboard's Quality Assessment tab. Stop the servers with Ctrl+C.

**6. Clean up.**

```bash
make clean
```

This deletes `data/embeddings/` and `data/quality/`, including the embeddings of your own files. The sample data, `.venv/` and the downloaded weights (in `~/.cache/torch`) stay.

## How much time do you have?

| Time | What to do |
|---|---|
| 15 minutes | [Run it](#run-it), steps 1 to 5. On a Mac, step 2 took 2 min 41 s. |
| 1 hour | The three [Try this](#try-this) experiments (about 4 minutes together on a Mac), then the [Bonus Content Guide](docs/GUIDE.md) with the dashboard. |
| 1 day | [Use your own data](#use-your-own-data): embed your own videos and photos and search them, then work through [Before production](#before-production). |

## Try this

Each experiment changes one thing and measures the effect. None of them needs Docker or a network. The numbers below are from a Mac on 2026-11-21; times vary with the machine and its load. The first two need step 2's embeddings.

**1. How many frames does a video embedding need?** The generator runs every 5th frame through ResNet-18 and averages them: 24 frames per 5-second clip. This re-embeds the 32 videos from fewer frames and compares with the saved embeddings.

```bash
make try-frame-rate
```

```
every Nth frame  frames    time similarity to saved  lowest  same top 3 per photo
              5      24    106s              1.0000   1.000                7 of 7
             10      12     54s              0.9993   0.999                6 of 7
             30       4     21s              0.9931   0.982                1 of 7
             60       2     10s              0.9800   0.929                0 of 7
            120       1      4s              0.9404   0.797                0 of 7
```

Time falls with the frame count, and the vectors stay over 0.99 similar down to 4 frames. The search results don't: with 4 frames, only 1 of the 7 photos keeps the same three closest videos. The videos sit so close together that small changes reorder them. Judge a sampling rate by the search results it gives, not by how similar the vectors are.

**2. Does the FAISS index type change the results?** `src/similarity/search.py` offers Flat (exact; the API uses it), IVF and HNSW. This builds each over the 39 embeddings and counts how many of each embedding's 5 exact nearest neighbors it returns.

```bash
make try-index-types
```

```
index                        recall@5  search time (all queries)
Flat                            100%                    0.58 ms
IVF, nprobe 1 (search.py)        15%                    1.42 ms
IVF, nprobe 2                    46%                    0.19 ms
IVF, nprobe 4                    81%                    0.26 ms
IVF, nprobe 8                   100%                    0.24 ms
HNSW (M=32)                     100%                    1.14 ms

IVF has nlist = 24 clusters for 39 vectors.
```

IVF as `search.py` builds it finds 15% of the right neighbors, because it searches 1 of 24 clusters (FAISS also warns it needs at least 936 training points for 24 clusters). At this size every index answers in about a millisecond, so Flat is the right choice; set `nprobe` before you switch to IVF.

**3. Can the quality check tell one dish from another?** Each video shows one dish, so it should pass against at most one of the 7 reference photos. This scores every video against every photo the way the quality check does (best of 8 frames) and counts the passes at four thresholds.

```bash
make try-quality-thresholds
```

```
threshold   pairs passed  videos passing 2+ photos  photos per video: mean (max)
     0.65    109 of 224                19 of 32                      3.4 (7)
     0.75     21 of 224                 5 of 32                      0.7 (6)
     0.80      1 of 224                 0 of 32                      0.0 (1)
     0.85      0 of 224                 0 of 32                      0.0 (0)

Scores range from 0.536 to 0.821. Gap between a video's best and second-best photo: median 0.018, largest 0.041.
Check against the guide: download (25) vs Salmon_Edamame.jpg = 0.7753
```

At the default 0.75, five videos pass against two or more different dishes and one against six; at 0.80 almost nothing passes. The best and second-best photo for a video differ by 0.018 on the median, so the threshold decides more than the dish does. An ImageNet model sees "a bowl of food", not which bowl.

## Use your own data

Put your files in a folder:

```
my_media/
  videos/   .mp4 .avi .mov     food preparation clips
  images/   .jpg .jpeg .png    photos of finished dishes (optional)
```

The file name without its extension becomes the ID you search by (`make similar ID=...`), so names must be unique across both folders and the sample data. Check the folder first. This reads every file and writes nothing:

```bash
make check-data DIR=my_media
```

It reports every problem with the file and the reason, and stops if there is any. On a test folder with deliberately bad files:

```
8 problem(s) in bad_media; nothing was written:
  videos/CLOSEUP.MP4: upper-case extension; the generator skips it. Rename it to CLOSEUP.mp4
  videos/broken.mp4: not a .mp4 video (no file header)
  videos/clip2.mp4: a Git LFS pointer, not the file (run git lfs pull)
  videos/download (3).mp4: data/embeddings already has 'download (3)' (from data/videos/download (3).mp4); rename the file
  videos/photo.jpg: not one of .mp4 .avi .mov; put it in images/
  images/bowl.jpg: same name as videos/bowl.mp4; their embeddings would overwrite each other
  images/empty.png: empty file
  images/tiny.png: too small (16x16), needs at least 32x32
```

It also checks for a video OpenCV can't open, one with no readable frames or no frame rate (the generator divides by it), one so long that its sampled frames would take more than 2 GB of memory, and a comma in the folder path (the generator splits its input on commas). When everything passes, embed the files and see their closest matches:

```bash
make load DIR=my_media
```

On a test folder with one video (sample `download (25)` mirrored and scaled down to 640x360) and one photo (the middle of `Tuna_Lover.jpg`), this took 16 s on a Mac:

```
my_media: 1 videos and 1 images. All checks passed.
...
Processed 1 videos and 1 images
...
Closest matches among 41 embeddings (cosine similarity; 1.0 is identical):
  mirrored_bowl                download (25) 0.989, download (12) 0.874, download (13) 0.870
  my_tuna_bowl                 Tuna_Lover 0.870, Miso_Salmon 0.836, House_Salmon 0.834
```

Both find the file they were made from. The embeddings go to `data/embeddings/` next to the sample ones, so after a restart of `make serve` the API searches them too (`make similar ID=mirrored_bowl`). The quality check reads videos from `data/videos/` and photos from `data/images/`; set `VIDEO_DIR` and `IMAGE_DIR` before `make serve` to point it at your folders. Loading the same folder again replaces its embeddings.

## What you end up with

A searchable index of your own videos and photos, an API and a dashboard on top of it, and measurements of how frame sampling, index type and thresholds change the answers.

Skills you'll practice:
- Turning video into one vector by sampling frames and averaging their embeddings
- Building and querying FAISS indexes, and measuring their recall against exact search
- Comparing videos with photos in one embedding space, and seeing where that breaks
- Choosing thresholds from measured score distributions
- Validating media files before they reach an embedding job

## Before production

This playbook runs on one machine with sample data. Before you run something like it for real:

1. **Keep videos and photos apart in the index, or filter by type.** One Flat index holds both, and a photo's five nearest neighbors are all photos (step 4). Search each modality in its own index, or filter on `media_type`. *Chapter 2, "Embeddings and Retrieval in Multimodal Data Architectures" (page 40).*
2. **Don't pass or fail dishes on a single ImageNet similarity.** At the default threshold of 0.75, five of 32 videos passed against two or more different dishes, and a video's best and second-best photo differ by 0.018 on the median ([Try this 3](#try-this)). Use a model that knows the dishes, or several reference photos per dish. *Chapter 4, "Validation, Transformation, Observability, and Annotation Across Modalities" (page 119).*
3. **Tune IVF before you use it.** `search.py` builds 24 IVF clusters for 39 vectors and searches 1, which found 15% of the true neighbors; `nprobe` 8 found 100% ([Try this 2](#try-this)). *Chapter 6, "Vector Databases" (page 180).*
4. **Choose the frame sampling by its search results.** Every 30th frame is five times faster than every 5th and gives vectors 0.993 similar, yet changes the top three videos for 6 of 7 photos ([Try this 1](#try-this)). *Chapter 4, "Balancing Cost, Latency, and Fidelity" (page 118).*
5. **Match IDs exactly.** The quality API takes the first file whose name starts with `video_id` and the first photo whose name contains `reference_image`, in file-system order: `"download"` checked `download (16)`, and `"Salmon"` picked `Salmon_Edamame.jpg`. *Chapter 12, "Pattern 1: On-the-Wire Contracts" (page 455).*
6. **Record how each vector was made.** The metadata says `"model_used": "resnet18"` even when you pass `--model resnet50`, and it doesn't record the frame sampling rate, so vectors made in different ways can end up in one index. *Chapter 8, "Data Versioning and Experiment Tracking for Multimodal AI" (page 276).*
7. **Stream frames instead of holding them.** The generator keeps every sampled frame of a video in memory at full resolution before it embeds any of them. `make check-data` refuses videos that would need more than 2 GB; the generator itself has no limit. *Chapter 9, "Modality-Specific Scaling Profiles" (page 332).*
8. **Don't use file names as IDs.** The generator skips `.MP4` and `.JPG` without a message, and two files with the same name overwrite each other's embedding. Give each file an ID and record its source. *Chapter 11, "Lineage and Provenance Tracking" (page 416).*
9. **Lock down uploads.** `POST /api/quality/upload_reference` saves the file under whatever name the client sends, with no authentication and no check of the content. *Chapter 11, "Protecting Data Across the Pipeline" (page 421).*

## What it costs

| Where you run it | Cost |
|---|---|
| Your machine | $0. Everything runs locally: no API keys, no paid services. The environment is about 1.1 GB, plus 45 MB of model weights. |
| A GitHub Codespace (2 cores, 8 GB, the default size; this repo asks for no larger one) | Estimated $0.18 per hour at GitHub's list price (November 2026). A free personal account includes 120 core-hours a month, about 60 hours on this machine. In CI, `make run` took 116 s in a freshly built devcontainer. |

## How it works

```mermaid
flowchart LR
  A["Cooking videos<br/>32 sample clips"] --> C["ResNet-18 embeddings<br/>every 5th frame, averaged"]
  B["Reference photos<br/>7 images"] --> C
  C --> D["Vector files<br/>.npy plus JSON metadata"]
  D --> E["FAISS index<br/>flat, IVF or HNSW"]
  E --> F["FastAPI<br/>similar videos, quality check"]
  F --> G["Dash dashboard<br/>PCA and t-SNE plots"]
  classDef key fill:#ffe8e3,stroke:#b4422e,color:#1f1a19
  class C key
```

- **Video Feature Extraction**: Extracts meaningful features from food preparation videos
- **Vector Embedding Generation**: Transforms video features into 512-dimensional vector embeddings using ResNet
- **Similarity Search**: Efficiently finds similar food preparations using vector similarity with FAISS
- **Quality Assessment**: Compares videos against reference images with configurable thresholds
- **Visualization**: Interactive dashboard to explore embeddings and quality assessment results

Everything runs on a laptop CPU with the bundled sample data (32 videos, 7 reference images). The first run downloads the ResNet-18 weights (about 45 MB) from download.pytorch.org.

For a step-by-step walkthrough with expected output and dashboard screenshots, see the **[Bonus Content Guide](docs/GUIDE.md)**. Its results reproduce exactly with this version (see [Expected output](#expected-output)).

## Run it the way the book does

The book doesn't print this repository; these are the original steps, and they still work as shown. [Run it](#run-it) above runs the same steps with `make`.

You need Python 3.12 or newer and about 1.2 GB of disk space for the environment.

```bash
# Clone the repository
git clone https://github.com/Data-Engineering-for-Multimodal-AI/playbook-04-bonus-multimodal-vector-similarity.git
cd playbook-04-bonus-multimodal-vector-similarity

# Use the provided installation script
chmod +x install.sh
./install.sh

# Or manually install dependencies
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`install.sh` uses `python3`. If that is older than 3.12, point it at a newer one: `PYTHON=python3.12 ./install.sh`. The versions in `requirements.txt` are pinned; on Linux, PyTorch comes from its CPU-only index, which the file adds.

Using [uv](https://docs.astral.sh/uv/) instead: `uv sync`, then prefix the Python commands with `uv run` (or use `make embeddings` and `make analyze`).

Then, with the virtual environment active:

```bash
export IMAGE_DIR=data/images
./run_pipeline.sh --generate-embeddings     # about 3-5 minutes on a laptop CPU
python analyze_embeddings.py
python test_similarity_search.py
```

and the API, quality check tool and dashboard as described below. The servers listen on this machine only (`127.0.0.1`); set `HOST=0.0.0.0` to reach them from another machine.

### Checks

```bash
make smoke    # or: uv run pytest -q
```

`make smoke` (about a minute on a laptop CPU) generates embeddings for 3 videos and the 7 reference images, then checks FAISS search, the analysis scripts, the dashboard's plot, the API through `run_pipeline.sh --start-api`, the quality check tool, and three scores from the guide. GitHub Actions runs it on Python 3.12 and 3.13, plus the `pip install -r requirements.txt` path.

`uv run pytest -q tests/test_own_data.py` checks the file checks behind `make check-data` (a few seconds). `make similar`, `make quality`, `make check-data` and `make load`: see [Run it](#run-it) and [Use your own data](#use-your-own-data).

## Detailed Implementation

### 1. Embedding Generation

The embedding generation process converts videos and images into 512-dimensional vectors using a pre-trained ResNet model:

```bash
export IMAGE_DIR=data/images
./run_pipeline.sh --generate-embeddings
```

#### How it Works:

1. **Video Processing**:
   - Loads videos from the specified directory
   - Extracts frames at regular intervals (every 5th frame by default)
   - Processes each frame through ResNet to extract features
   - Averages the frame embeddings to create a single video embedding
   - Normalizes the embeddings to ensure consistent similarity calculations

2. **Image Processing**:
   - Loads reference images from the images directory
   - Processes each image through the same ResNet model
   - Normalizes the embeddings for consistent comparison with video embeddings

3. **Output**:
   - Each embedding is saved as a .npy file in the data/embeddings directory
   - Metadata is saved alongside each embedding in JSON format
   - For videos: includes source path, duration, frame count, and processing time
   - For images: includes source path, resolution, and processing time

#### Technical Details:

- Uses transfer learning with ResNet-18 pretrained on ImageNet
- Removes the classification layer to extract 512-dimensional feature vectors
- Applies L2 normalization to embeddings for optimal cosine similarity calculation
- Processes both images and videos through the same pipeline for compatibility

### 2. Similarity Search API

The API server provides endpoints for searching similar videos and performing quality checks:

```bash
export API_PORT=8085
export IMAGE_DIR=data/images
./run_pipeline.sh --start-api
```

#### API Architecture:

1. **FastAPI Backend**:
   - RESTful API with documented endpoints (Swagger available at /docs)
   - Handles requests for similarity search and quality assessment
   - Maintains an in-memory FAISS index for fast similarity queries
   - Processes quality check requests by comparing videos to reference images

2. **FAISS Index**:
   - Creates a high-performance vector similarity search index
   - Supports different index types (Flat, IVF, HNSW)
   - Optimized for fast nearest-neighbor search in high-dimensional space
   - Automatically rebuilt when new embeddings are detected

3. **Quality Check**:
   - Loads video frames and reference images
   - Computes frame-by-frame similarity scores
   - Determines quality based on configurable thresholds
   - Generates detailed reports saved to the quality directory

#### API Endpoints:

- `GET /api/videos`: List all available videos
- `GET /api/quality/reference_images`: List all reference images
- `POST /api/quality/check`: Check quality of a video against a reference image
- `GET /api/quality/reports`: Get all quality reports
- `GET /api/similar/{video_id}`: Find videos similar to a specific video
- `POST /api/search`: Search for videos using a custom query

### 3. Dashboard Visualization

The dashboard provides an interactive interface to explore embeddings and assess quality:

```bash
export API_PORT=8085
export DASHBOARD_PORT=8095
export API_URL="http://localhost:8085"
./run_pipeline.sh --start-dashboard
```

#### Dashboard Features:

1. **Vector Embedding Visualization**:
   - Interactive 2D plot using PCA (Principal Component Analysis)
   - Visualizes relationships between videos and reference images
   - Color-coded data points for easy identification
   - Hover tooltips with detailed information

2. **Quality Assessment Interface**:
   - Select videos and reference images from dropdown menus
   - Configure quality threshold with a slider (0.5-0.95)
   - View side-by-side comparison of video frames and reference images
   - See detailed similarity scores and assessment results

3. **Similarity Search**:
   - Find videos similar to a selected video
   - View ranked results with similarity scores
   - Visualize embedding clusters and patterns

#### Technical Implementation:

- Built with Dash and Plotly for interactive visualizations
- Communicates with the API server using HTTP requests
- Updates visualizations in real-time as new data becomes available
- Responsive design for different screen sizes

### 4. Quality Check Tool

The quality check tool provides a command-line interface for assessing video quality:

```bash
export API_PORT=8085
export IMAGE_DIR=data/images
./run_pipeline.sh --quality-check
```

#### Quality Assessment Process:

1. **Initialization**:
   - Loads available videos and reference images
   - Prompts user to select a video, reference image, and threshold

2. **Assessment**:
   - Extracts frames from the selected video
   - Generates embeddings for video frames
   - Compares each frame to the reference image embedding
   - Finds the best matching frame and its similarity score

3. **Result Determination**:
   - PASSED: Similarity score ≥ threshold (good quality match)
   - FAILED: Similarity score < threshold (poor quality match)
   - Quality reports include detailed frame-by-frame similarity metrics

4. **Output**:
   - Detailed assessment with similarity scores and threshold information
   - Processing time and technical details
   - Option to view all quality reports in a tabular format

#### Similarity Score Interpretation:

- 0.75-0.85: Excellent match (very similar preparation)
- 0.65-0.75: Good match (similar preparation with minor differences)
- 0.55-0.65: Fair match (recognizable but with significant differences)
- Below 0.55: Poor match (different preparation or significant issues)

## Troubleshooting

### Common Issues:

1. **Port Conflicts**:
   - If you encounter "address already in use" errors, change the port:
   ```bash
   export API_PORT=8086  # Use a different port number
   ```

2. **Image Directory Not Found**:
   - Ensure the IMAGE_DIR environment variable points to the correct path:
   ```bash
   export IMAGE_DIR=data/images
   ```

3. **No Embeddings Found**:
   - Run the embedding generation step first:
   ```bash
   ./run_pipeline.sh --generate-embeddings
   ```

4. **Dashboard Connection Issues**:
   - Make sure the API server is running
   - Verify the API_URL points to the correct address and port:
   ```bash
   export API_URL="http://localhost:8085"
   ```

5. **`OMP: Error #15` or a hang on macOS, in your own script**: PyTorch and FAISS each bundle their own copy of the OpenMP runtime on macOS. The project's scripts and servers work (the smoke tests and the runs below check them), but a script of your own that runs FAISS searches and PyTorch models in its main thread can abort with this error or hang. Run the two in separate processes, or call the API for searches.

6. **Quality tool numbering**: the tool numbers videos in the order the file system lists them, which can differ between machines. Check the name it prints ("Checking quality of download (25) ...") rather than relying on the number.

7. **`[h264 @ ...] mmco: unref short failure`** while generating embeddings: a harmless message from the video decoder about a few of the clips. The frames are still read.

8. **`install.sh` says Python 3.12 or higher is required**: run `PYTHON=python3.12 ./install.sh` (or any newer Python).

## Tested on

| | |
|---|---|
| Date | 2026-10-23 |
| OS | macOS 26.5.1 (arm64); GitHub Actions `ubuntu-latest` |
| Python | 3.12.15 and 3.13.16 |
| Key packages | torch 2.14.1, torchvision 0.29.1, faiss-cpu 1.15.1, numpy 2.5.4, opencv-python-headless 5.0.0.93, fastapi 0.162.0, dash 4.4.1, plotly 7.1.0, pandas 3.1.0 |
| Install time | `./install.sh`: 68 s (environment 1.2 GB) |
| Embeddings | All 32 videos and 7 images: about 3 minutes (170 s) on an Apple-silicon laptop CPU |

Every command in this README and the guide was run from a fresh clone of this branch on Python 3.12. The embeddings give the same analysis output as the first-edition code with its original versions (NumPy 1.26, OpenCV 4.11), and as the guide.

## Differences from the first edition

| What | First edition | Now | Why |
|---|---|---|---|
| Clone URL and folder | `github.com/yourusername/ByteEatsVectorSimilaritySearch` | `playbook-04-bonus-multimodal-vector-similarity` | The repository's actual location |
| Python | 3.8+ (`install.sh`), 3.10+ (README) | 3.12+ | Current dependencies |
| `install.sh` | Rejected every Python from 3.10 on ("Python 3.8 or higher is required") | Accepts 3.12+; `PYTHON=` picks the interpreter | Its version check read 3.12 as 31 |
| Servers | API and quality API on `0.0.0.0`; dashboard on `0.0.0.0` in Flask/Dash debug mode | `127.0.0.1`, debug off; `HOST=0.0.0.0` and `DASH_DEBUG=1` opt in | Anyone on the network could reach them, and debug mode must not be exposed |
| Dashboard startup line | `Dash is running on http://0.0.0.0:8095/` | `Dash is running on http://127.0.0.1:8095/` | Same reason |
| Guide step 5 | Showed the API command (`--start-api`) with the dashboard's output | Shows both commands | Typo |
| `test_similarity_search.py` custom query | Random noise, so its scores changed on every run | Seeded: the same scores every run | Reproducible output |
| API embeddings folder | `run_pipeline.sh` exported `EMBEDDINGS_DIR`; the API read `EMBEDDING_DIR` | Both work | Bug |
| API startup | Loaded the embeddings and models twice | Once | Left over from the `on_event` to `lifespan` migration |
| Quality checker model | `resnet18(pretrained=True)` (deprecation warning) | `weights=ResNet18_Weights.IMAGENET1K_V1` | Same weights; `pretrained=` is deprecated |
| `scripts/cleanup.py` | `--temp` and `--pycache` also cleaned inside `venv/` | Skips `.git` and virtual environments | Bug |
| Committed outputs | `data/embeddings/` (39 metadata files without their embeddings), `data/embeddings_test/`, `data/results/` from April 2025 runs | Not in git; generated by the steps | Every run rewrote them |
| Sample orders | Named three real San Francisco restaurants, with invented ratings and reviews | Fictional names (Sample Seafood House, Sample Poke Bar, Sample Bowl Kitchen) | The reviews were invented; they shouldn't name real businesses |
| Dependencies | Version ranges, `numpy<2`, no lock | Pinned from `uv.lock`; NumPy 2, OpenCV 5 (headless); PyTorch CPU build on Linux | Reproducible installs; the results are unchanged |

Details are in [CHANGELOG.md](CHANGELOG.md).

## Data and licenses

| Files | Source | License |
|---|---|---|
| `data/videos/` (32 clips), `data/images/` (7 reference photos) | Created by the author with a Google generative video model | MIT |
| `data/orders/multirestaurant_orders.jsonl` | Generated by the author; fictional restaurants | MIT |
| `docs/images/` (11 screenshots and frames) | The author's runs of the dashboard | MIT |

None of it shows a real restaurant, kitchen, robot, customer or person. [data/README.md](data/README.md) lists every file and what uses it.

The full list, with sources, licenses and citations, is in [DATA_SOURCES.md](DATA_SOURCES.md).

## Expected output

From a fresh clone on 2026-10-23, macOS 26.5.1 (arm64), Python 3.12.15.

**Embedding generation** (`./run_pipeline.sh --generate-embeddings`; progress bars and decoder messages removed):

```
Using device: cpu

Processing directory: data/videos
In directory data/videos:
  Found 32 video files and 0 image files
Processing 32 videos...

Processing directory: data/images
In directory data/images:
  Found 0 video files and 7 image files
Processing 7 images...

Summary:
Processed 32 videos and 7 images
Total processing time: 122.65 seconds
Average processing time: 3.145 seconds per file
Embeddings saved to data/embeddings
Embeddings generation complete.
```

**`python analyze_embeddings.py`**: identical to [Step 2 of the guide](docs/GUIDE.md#step-2-analyzing-the-embeddings), for example:

```
Found 32 video embeddings and 7 image embeddings
Video embedding shape: (512,)
Image embedding shape: (512,)
✓ Embeddings have compatible shapes

Top video matches for each reference image:

Tuna_Lover:
  1. download (15): 0.7764
  2. download (12): 0.7535
  3. download (14): 0.7260
...
Embedding statistics:
Average video embedding magnitude: 0.8971
Average image embedding magnitude: 0.9361
Similarity between average video and image embedding: 0.7708
```

**`python test_similarity_search.py`**: identical to [the guide](docs/GUIDE.md#running-the-test-script) up to the custom query, which is now seeded:

```
Custom query using Tuna_Lover embedding:
  1. Tuna_Lover: 0.6268
  2. Miso_Salmon: 0.5974
  3. House_Salmon: 0.5850
  4. Miso_Chicken: 0.5688
  5. Kid's_Crab_Bowl: 0.5591
```

**Quality checks**, through the API and the quality tool: the guide's four examples give the same scores.

| Video | Reference image | Threshold | Score | Result |
|---|---|---|---|---|
| download (25) | Salmon_Edamame.jpg | 0.80 | 0.7753 | FAILED (Needs review) |
| download (20) | Salmon_Edamame.jpg | 0.75 | 0.6371 | FAILED (Needs review) |
| download (15) | Miso_Chicken.jpg | 0.75 | 0.7522 | PASSED (Acceptable) |
| download (9) | Miso_Salmon.jpg | 0.65 | 0.6640 | PASSED (Acceptable) |

**API startup** (`./run_pipeline.sh --start-api` with `API_PORT=8085`; ready after about 30 seconds):

```
Starting ByteEats Vector Similarity Search API on port 8085
Loading 39 embeddings...
Loaded 39 embeddings with shape (39, 512)
Built Flat index with 39 vectors in 0.003 seconds
Using device: cpu
Using device: cpu
API initialized with 39 embeddings
INFO:     Uvicorn running on http://127.0.0.1:8085 (Press CTRL+C to quit)
```

`test_api_client.py` and `test_quality_api.py` run against it and end with `All API tests completed!`. The dashboard (`./run_pipeline.sh --start-dashboard`) prints `Dash is running on http://127.0.0.1:8095/`, and its PCA plot is titled `PCA Projection (Explained variance: 0.28, 0.07)`.

## Project structure

```
├── src/
│   ├── embeddings/generator.py       # ResNet-18 video and image embeddings
│   ├── similarity/search.py          # FAISS index (Flat, IVF, HNSW) and search
│   ├── api/main.py                   # Similarity search API (includes the quality endpoints)
│   ├── api/quality_check_api.py      # Quality check endpoints
│   ├── api/run_quality_api.py        # Quality check API on its own
│   ├── api/dashboard.py              # Dash dashboard
│   └── utils/                        # quality_checker.py, init.py (setup helpers)
├── scripts/                          # quality_check.py (CLI tool), setup_directories.py, cleanup.py,
│                                     # ask_api.py (make similar, make quality), own_media.py (make check-data, make load)
├── experiments/                      # make try-*: the three Try this experiments
├── data/                             # Sample videos, images and orders (see data/README.md)
├── docs/GUIDE.md, docs/images/       # Bonus content guide and screenshots
├── analyze_embeddings.py, test_similarity_search.py, test_api_client.py, test_quality_api.py
├── run_pipeline.sh, install.sh
├── tests/test_smoke.py, tests/test_own_data.py, Makefile
├── pyproject.toml, uv.lock           # Dependencies (uv)
├── requirements.txt                  # Pinned, exported from uv.lock
├── CHANGELOG.md
└── LICENSE
```

## Performance Considerations

For optimal performance when scaling to larger datasets:

1. **Embedding Generation**:
   - Processing thousands of videos requires distributed computation
   - Consider using GPU acceleration for 10-20x speedup
   - Batch processing for efficient resource utilization

2. **Similarity Search**:
   - FAISS indexes can be configured for different performance profiles:
     - Flat: Most accurate but slower for large collections
     - IVF: Faster but slightly less accurate
     - HNSW: Best balance of speed and accuracy for large datasets

3. **Memory Management**:
   - For large datasets, consider memory-mapped storage of embeddings
   - Implement pagination for API results
   - Use quantization techniques to reduce embedding size (FP16, INT8)

## Data Engineering Highlights

This project showcases advanced data engineering techniques:

- **Complex Data Transformation**: Converting raw video data into structured vector embeddings
- **Transfer Learning**: Using pre-trained ResNet models to extract visual features
- **Temporal Aggregation**: Averaging frame embeddings for consistent video representation
- **Fast Similarity Search**: Using FAISS for efficient nearest-neighbor queries
- **Cross-Modal Comparison**: Matching videos against images using the same embedding space

If this playbook helped you, a star helps other readers find it.

## License

The ByteEats Vector Similarity Search project is licensed under the MIT License. The sample data in `data/` and the screenshots in `docs/images/` are MIT-licensed too.

---

Part of [The Playbooks](https://github.com/Data-Engineering-for-Multimodal-AI/playbooks), the companion code for the book. If this playbook helped you, star that repo so other readers can find it.

[The book](https://oreil.ly/data-engineering-multimodal) · [All playbooks](https://github.com/Data-Engineering-for-Multimodal-AI/playbooks#playbooks) · Previous: [Playbook 04](https://github.com/Data-Engineering-for-Multimodal-AI/playbook-04-multimodal-ingestion-pipeline) · Next: [Playbook 05](https://github.com/Data-Engineering-for-Multimodal-AI/playbook-05-multimodal-feature-engineering)
<!-- Substack post for this playbook: add link here -->
