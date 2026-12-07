# FlyRank – AI Image Relevance Engine

An offline-first image matching service built with **Python, FastAPI, PostgreSQL, Docker, and Sentence Transformers**. FlyRank registers an image catalog, generates local embeddings for selected images, and ranks relevant images for posts using cosine similarity and metadata-based validation.

---

## 1. Project Overview

FlyRank is designed to find relevant images for written content without depending on an external image-analysis API in its default workflow.

The system:

- Registers all 41 catalog images in PostgreSQL.
- Processes only eight selected metadata-backed images.
- Keeps the remaining 33 images registered but unprocessed.
- Loads image metadata from local JSON files.
- Generates embeddings locally using Sentence Transformers.
- Compares image and post embeddings using cosine similarity.
- Ranks image suggestions by raw similarity score.
- Uses a mismatch guard to reject incompatible subjects.
- Returns explanations for rejected candidates.
- Provides API responses that can be displayed on a results page.

### Key Features

| Feature | Implementation |
|---|---|
| Backend | Python + FastAPI |
| Database | PostgreSQL |
| Containerization | Docker Compose |
| Image metadata | Local JSON files |
| Embedding model | `sentence-transformers/all-mpnet-base-v2` |
| Embedding dimensions | 768 |
| Similarity algorithm | Cosine similarity |
| Matching validation | Metadata and subject mismatch guard |
| Default processing mode | Offline |
| Default embedding mode | Local |

---

## 2. Project Goals and Processing Scope

The project maintains a catalog of 41 images across four animal categories.

Only eight selected images are processed and embedded.

| Category | Registered | Embedded | Unprocessed |
|---|---:|---:|---:|
| Red Fox | Included in 41 | 2 | Remaining records |
| Wolf | Included in 41 | 2 | Remaining records |
| Cat | Included in 41 | 2 | Remaining records |
| Dog | Included in 41 | 2 | Remaining records |
| **Total** | **41** | **8** | **33** |

### Selected Images

The eight selected images are:

- `fox_1.jpg`
- `fox_2.jpg`
- `wolf_1.jpg`
- `wolf_2.jpg`
- `cat_1.jpg`
- `cat_2.jpg`
- `Dog_1.jpg`
- `dog_2.jpg`

The remaining 33 image records remain registered in PostgreSQL without embeddings.

This selective processing approach reduces unnecessary computation while allowing the matching engine to demonstrate semantic matching across four categories.

---

## 3. System Architecture

FlyRank uses separate components for image registration, metadata processing, embedding generation, similarity calculation, and result generation.

### Architecture Flow Diagram

```mermaid
flowchart TD
    A[Image Corpus - 41 Images] --> B[FastAPI Registration]
    B --> C[(PostgreSQL Database)]
    C --> D[Image Processing Job]
    D --> E{Selected Image?}
    E -->|No| F[Remain Registered and Pending]
    E -->|Yes| G[Offline Metadata Loader]
    G --> H[Validate Local JSON Metadata]
    H --> I[Sentence Transformers]
    I --> J[Generate 768-D Embedding]
    J --> K[(Store Metadata and Embedding)]
    K --> L[Post Matching Request]
    L --> M[Generate Post Embedding]
    M --> N[Cosine Similarity]
    N --> O[Rank Candidates]
    O --> P[Metadata and Subject Guard]
    P --> Q[Accepted and Rejected Suggestions]
    Q --> R[JSON API Response]
    R --> S[Results Page]
```

### Matching Sequence Diagram

```mermaid
sequenceDiagram
    participant U as User
    participant API as FastAPI
    participant DB as PostgreSQL
    participant M as Local Metadata
    participant ML as Sentence Transformers
    participant G as Matching Guard

    U->>API: Create or select a post
    API->>DB: Retrieve post and image records
    API->>ML: Generate post embedding
    ML-->>API: 768-dimensional vector
    API->>DB: Retrieve compatible image embeddings
    DB-->>API: Candidate images and metadata
    API->>API: Calculate cosine similarity
    API->>API: Sort candidates by score
    API->>G: Validate candidate compatibility
    G-->>API: Accepted or rejected with reason
    API->>DB: Store suggestions
    API-->>U: Ranked matching response
```

---

## 4. Offline Processing Workflow

The default application configuration is:

```env
VISION_MODE=offline
EMBEDDING_MODE=local
METADATA_DIR=./metadata
IMAGE_STORAGE_DIR=./images
SIMILARITY_THRESHOLD=0.65
LOW_CONFIDENCE_THRESHOLD=0.5
HF_HOME=./model-cache
```

The supported offline workflow does not require Gemini or another external image-analysis API.

### Processing Steps

1. Image records are registered in PostgreSQL.
2. The background processing job receives the selected image IDs.
3. The offline metadata loader searches the local `metadata/` directory.
4. Metadata is validated against the expected structure.
5. The local embedding model generates a 768-dimensional vector.
6. Metadata, embedding, and model information are stored in PostgreSQL.
7. Images without selected processing instructions remain unprocessed.

### Metadata Example

Example metadata for a red fox:

```json
{
  "image_filename": "fox_1.jpg",
  "subject": "red fox",
  "category": "red_fox",
  "description": "A red fox standing on snow, shown in side view.",
  "attributes": [
    {
      "name": "pose",
      "value": "standing"
    },
    {
      "name": "setting",
      "value": "snow"
    }
  ],
  "confidence": null,
  "metadata_source": "manual_visual_review",
  "model": null
}
```

The local metadata is used to create descriptive text for embedding generation.

---

## 5. Embedding Generation and Similarity Calculation

FlyRank uses:

**Model:** `sentence-transformers/all-mpnet-base-v2`

The model converts image descriptions and post content into numerical vectors with 768 dimensions.

The resulting vectors are stored in PostgreSQL.

### Cosine Similarity

Similarity is calculated using cosine similarity:

\[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Where:

- A represents the post embedding.
- B represents the candidate image embedding.
- A higher score indicates greater semantic similarity.

### Matching Rules

- Only valid embeddings from compatible models are compared.
- The query image is excluded from its own suggestions.
- Scores are compared without rounding.
- Suggestions are sorted in descending similarity order.
- The configured threshold determines whether a candidate passes the similarity requirement.
- The mismatch guard checks subject and metadata compatibility.

A candidate must pass both the similarity requirement and the applicable metadata checks to be accepted.

---

## 6. Mismatch Guard

The mismatch guard prevents semantically related but incorrect images from being accepted.

For example, a fox and a wolf may both appear in wildlife-related content, but they are different animal subjects.

### Example

**Post:**

Title: `Red Fox in the Forest`

Content: `A red fox spotted in the forest`

**Expected behavior:**

- Red fox candidates should be accepted if they pass the configured checks.
- Wolf candidates should be rejected because their subject does not match.
- Dog candidates should also be rejected.
- Every rejected candidate should include an explanation.

Example rejection:

```text
Animal category mismatch: expected fox, detected wolf.
```

The API can return accepted and rejected candidates together, allowing the caller to inspect the ranking and the reasons behind each decision.

---

## 7. API Documentation

The FastAPI application exposes endpoints for image registration, processing, post management, and matching.

Interactive API documentation is available at:

```text
http://localhost:8000/docs
```

### Main Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check application health |
| GET | `/images` | Retrieve registered images |
| POST | `/jobs/image-processing` | Start image processing |
| POST | `/posts` | Create a post |
| GET | `/posts` | Retrieve posts |
| GET | `/posts/{post_id}` | Retrieve a specific post |
| GET | `/posts/{post_id}/images` | Retrieve ranked image suggestions |
| GET | `/images/{id}/similar` | Find similar images |

Use `/docs` to inspect request bodies, response schemas, and any additional available endpoints.

### Example: Create a Post

Request:

```http
POST /posts
Content-Type: application/json
```

Example body (adjust to the request schema shown in `/docs`):

```json
{
  "title": "Red Fox in the Forest",
  "content": "A red fox spotted in the forest"
}
```

### Example: Retrieve Matching Suggestions

```http
GET /posts/7/images
```

The endpoint returns ranked image suggestions for the saved post.

### Example Successful Response

The following illustrates the expected behavior using the observed similarity scores from the fox matching test. It assumes the 0.65 threshold and the species mismatch check are active.

```json
{
  "status": "matched",
  "suggestions": [
    {
      "image_id": 22,
      "filename": "fox_1.jpg",
      "path": "red_fox/fox_1.jpg",
      "similarity_score": 0.6874017493996046,
      "accepted": true,
      "reason": null
    },
    {
      "image_id": 24,
      "filename": "fox_2.jpg",
      "path": "red_fox/fox_2.jpg",
      "similarity_score": 0.6687891709841064,
      "accepted": true,
      "reason": null
    },
    {
      "image_id": 32,
      "filename": "wolf_1.jpg",
      "path": "wolf/wolf_1.jpg",
      "similarity_score": 0.5421580259496088,
      "accepted": false,
      "reason": "Animal category mismatch: expected fox, detected wolf."
    },
    {
      "image_id": 34,
      "filename": "wolf_2.jpg",
      "path": "wolf/wolf_2.jpg",
      "similarity_score": 0.42287776347971334,
      "accepted": false,
      "reason": "Animal category mismatch: expected fox, detected wolf."
    },
    {
      "image_id": 11,
      "filename": "Dog_1.jpg",
      "path": "Dog/Dog_1.jpg",
      "similarity_score": 0.39920833353521695,
      "accepted": false,
      "reason": "Animal category mismatch: expected fox, detected dog."
    }
  ],
  "reason": "Rejected 3 candidate(s): Animal category mismatch: expected fox, detected wolf.; Animal category mismatch: expected fox, detected wolf.; Animal category mismatch: expected fox, detected dog."
}
```

**Note:** This is an illustrative combined response based on the previously observed scores and the intended guard behavior. Capture and use the actual response from your final running application as submission evidence.

### No-Match Response

If no candidate passes the matching requirements, the API returns:

```json
{
  "status": "no_match",
  "suggestions": [
    {
      "image_id": 22,
      "filename": "fox_1.jpg",
      "path": "red_fox/fox_1.jpg",
      "similarity_score": 0.6874017493996046,
      "accepted": false,
      "reason": "Similarity is below the configured threshold."
    }
  ],
  "reason": "No candidate met the matching requirements."
}
```

The score and rejection reason are retained so callers can understand why a candidate was not accepted.

---

## 8. Results Page

The project includes a results page at:

```text
src/static/results.html
```

The page displays matching information returned by the backend.

It presents:

- Image filename and path.
- Cosine similarity score.
- Accepted or rejected status.
- Rejection explanation when applicable.
- Ranked suggestions.

The page uses backend results rather than calculating similarity independently.

---

## 9. Database Design

PostgreSQL stores image records, metadata, embeddings, posts, processing jobs, and matching suggestions.

The main database entities include:

| Table | Purpose |
|---|---|
| `images` | Registered image details, metadata, status, and embeddings |
| `posts` | User-created post content and post embeddings |
| `jobs` | Background processing job information and progress |
| `suggestions` | Similarity scores, acceptance status, and rejection reasons |

The embedding vectors are stored in the database using the project's configured array representation.

The application preserves existing records during startup. Registration adds missing image paths rather than truncating or resetting existing data.

---

## 10. Repository Structure

```text
.
├── src/
│   ├── api.py
│   ├── config.py
│   ├── database.py
│   ├── models.py
│   ├── offline_metadata.py
│   ├── register_images.py
│   ├── main.py
│   ├── schemas.py
│   └── static/
│       └── results.html
│
├── metadata/
│   ├── README.md
│   ├── wolf/
│   ├── cat/
│   ├── Dog/
│   └── red_fox/
│
├── images/
│   └── image corpus
│
├── tests/
│   ├── test_registration.py
│   ├── test_offline_metadata.py
│   ├── test_image_processing.py
│   └── test_image_api_contract.py
│
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 11. Installation and Setup

### Prerequisites

Install the following:

- Docker Desktop
- Docker Compose
- Git

The local Python environment is optional when running the application entirely through Docker.

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_FOLDER>
```

### Step 2: Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a template.

Example:

```env
VISION_MODE=offline
EMBEDDING_MODE=local
METADATA_DIR=./metadata
IMAGE_STORAGE_DIR=./images
SIMILARITY_THRESHOLD=0.65
LOW_CONFIDENCE_THRESHOLD=0.5
HF_HOME=./model-cache
```

Ensure that the database variables in `.env` match the settings in `docker-compose.yml`.

Do not commit `.env` to GitHub.

### Step 3: Start the Application

Build and start the containers:

```bash
docker compose up -d --build
```

Check the running containers:

```bash
docker compose ps
```

### Step 4: Check Application Health

```bash
curl http://localhost:8000/health
```

You can also open:

```text
http://localhost:8000/docs
```

### Step 5: Verify Image Registration

```bash
curl "http://localhost:8000/images?limit=10"
```

Application startup registers missing image paths without resetting existing records.

### Step 6: Process the Selected Images

Use the processing endpoint in Swagger:

```text
POST /jobs/image-processing
```

Provide the selected image IDs in the request body:

```json
{
  "image_ids": [1, 3, 11, 14, 22, 24, 32, 34]
}
```

The actual IDs must match the image records in your database.

Check the background job status using the available job endpoint in `/docs`.

The intended final processing state is:

- 41 registered image records.
- 8 processed images with valid embeddings.
- 33 registered images remaining unprocessed.

Do not submit until the database confirms these counts.

### Step 7: Create a Post and Test Matching

Use `POST /posts` to create a post.

For example:

```json
{
  "title": "Red Fox in the Forest",
  "content": "A red fox spotted in the forest"
}
```

Use the returned post ID with:

```text
GET /posts/{post_id}/images
```

Verify that relevant fox images rank above wolf and dog candidates and that incompatible subjects are rejected.

---

## 12. Running Automated Tests

The project includes tests for image registration, offline metadata validation, processing, and API response contracts.

Run the test suite inside the API container:

```bash
docker compose exec api pytest -q
```

If the test dependencies are installed only in a local virtual environment, run:

```bash
pytest -q
```

Tests should confirm:

- Image registration does not create duplicate paths.
- Offline metadata is validated.
- Selected images are processed.
- Embeddings have the expected dimensions.
- Similarity scores are calculated from stored vectors.
- Candidates are ranked in descending score order.
- The query image is excluded from its own results.
- Different animal subjects are not treated as equivalent.
- Invalid candidates receive rejection reasons.
- API responses follow the expected schema.

Use actual test output in the project's evidence documentation.

---

## 13. Validation and Evaluation

The current project includes automated checks for its registration, processing, metadata, embedding, and matching behavior.

### Current Dataset Scope

| Metric | Target |
|---|---:|
| Registered images | 41 |
| Embedded images | 8 |
| Unprocessed images | 33 |
| Categories | 4 |
| Embedding dimensions | 768 |

### Matching Evaluation

A labeled evaluation dataset is planned but is not currently included. Therefore, no top-1 precision value is claimed.

To evaluate matching quality, create:

```text
evaluation/
└── examples.json
```

Example structure:

```json
{
  "examples": [
    {
      "post_id": 7,
      "expected_image_id": 22
    }
  ]
}
```

Run the evaluator:

```bash
python -m src.evaluate_matching --dataset evaluation/examples.json
```

The evaluation script should compare the expected image with the first accepted suggestion and report top-1 precision.

Only report evaluation results after running the evaluator against a real labeled dataset.

---

## 14. Configuration Reference

| Variable | Purpose |
|---|---|
| `VISION_MODE` | Selects offline or supported vision processing mode |
| `EMBEDDING_MODE` | Selects local or supported embedding mode |
| `METADATA_DIR` | Location of local metadata JSON files |
| `IMAGE_STORAGE_DIR` | Location of image files |
| `SIMILARITY_THRESHOLD` | Minimum similarity required for acceptance |
| `LOW_CONFIDENCE_THRESHOLD` | Minimum accepted classification confidence |
| `HF_HOME` | Local Hugging Face model cache location |

Default supported configuration:

```env
VISION_MODE=offline
EMBEDDING_MODE=local
```

Gemini integration is optional and is not required for the default offline workflow.

---

