# AI Image Relevance

AI Image Relevance is an offline-first image matching service built with **Python, FastAPI, PostgreSQL, Docker, and Sentence Transformers**. It registers an image catalog, processes selected images using locally stored metadata, generates semantic embeddings, and ranks relevant images for a given post using cosine similarity.

The system also includes a mismatch guard that checks image metadata, subject compatibility, confidence, and similarity thresholds before accepting a suggestion.

The default workflow uses local processing and does not require an external image-analysis API.

---

## 1. Project Objectives

The main objectives of this project are:

- Register all 41 catalog images in PostgreSQL.
- Keep all registered image records available in the database.
- Process only eight selected metadata-backed images.
- Generate embeddings locally using Sentence Transformers.
- Compare image and post embeddings using cosine similarity.
- Rank suggestions from highest to lowest similarity.
- Reject unsuitable suggestions using a metadata-based mismatch guard.
- Return similarity scores, acceptance status, and rejection reasons through the API.
- Provide an API results page to display matching results.
- Keep external AI services optional and outside the default offline workflow.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Backend framework | FastAPI |
| Database | PostgreSQL |
| ORM | SQLAlchemy |
| Containerization | Docker and Docker Compose |
| Embedding model | sentence-transformers/all-mpnet-base-v2 |
| Embedding library | Sentence Transformers |
| Similarity algorithm | Cosine similarity |
| Metadata validation | Pydantic |
| Frontend results page | HTML |
| Testing | Pytest |

## 3. System Configuration

The default configuration is:

```env
VISION_MODE=offline
EMBEDDING_MODE=local
METADATA_DIR=./metadata
IMAGE_STORAGE_DIR=./images
SIMILARITY_THRESHOLD=0.65
LOW_CONFIDENCE_THRESHOLD=0.5
HF_HOME=./model-cache
```

### Offline processing

- `VISION_MODE=offline` loads image descriptions and attributes from local JSON metadata files.
- `EMBEDDING_MODE=local` generates embeddings using Sentence Transformers.
- No external image-analysis API is required for the supported default workflow.
- Image metadata is loaded from the local `metadata/` directory.
- The embedding model used is `sentence-transformers/all-mpnet-base-v2`.

**Note:** The model must be available in the local Hugging Face cache. Its initial download may require an internet connection if it has not already been cached.

## 4. Image Corpus and Processing

The project maintains a catalog of 41 registered images across four animal categories.

| Category | Registered | Processed |
|---|---:|---:|
| Red Fox |  |  |
| Wolf |  |  |
| Cat |  |  |
| Dog |  |  |
| **Total** | **41** | **8** |

Only the following eight images are selected for offline metadata processing and embedding generation:

- `fox_1.jpg`
- `fox_2.jpg`
- `wolf_1.jpg`
- `wolf_2.jpg`
- `cat_1.jpg`
- `cat_2.jpg`
- `Dog_1.jpg`
- `dog_2.jpg`

The remaining 33 images stay registered in PostgreSQL but are not processed or embedded.

This is an intentional processing policy, not a registration failure.

## 5. System Architecture

The following diagram illustrates the complete processing and matching workflow.

```mermaid
flowchart TD
    A["Image Corpus<br/>41 Images"] --> B["Image Registration API"]
    B --> C[("PostgreSQL Database<br/>41 Registered Records")]

    C --> D["Select 8 Images"]
    D --> E["Offline Metadata Loader"]
    E --> F{"Metadata Available?"}

    F -->|Yes| G["Validate Metadata"]
    F -->|No| H["Remain Pending<br/>No Embedding"]

    G --> I["Sentence Transformers<br/>all-mpnet-base-v2"]
    I --> J["Generate 768-D Embeddings"]
    J --> K[("Store Metadata<br/>and Embeddings")]

    L["Post Title and Content"] --> M["Generate Post Embedding"]
    M --> N["Cosine Similarity"]
    K --> N

    N --> O["Rank Candidates<br/>Highest Score First"]
    O --> P["Mismatch Guard"]
    P --> Q{"Pass Validation?"}

    Q -->|Yes| R["Accepted Suggestions"]
    Q -->|No| S["Rejected Suggestions<br/>With Reasons"]

    R --> T["Matching API Response"]
    S --> T
    T --> U["Results Page"]
```

### Architecture components

1. **Image Registration:** Registers the image catalog in PostgreSQL.
2. **Offline Metadata Loader:** Reads metadata from local JSON files.
3. **Metadata Validation:** Checks the structure and required metadata fields.
4. **Embedding Generator:** Creates local 768-dimensional embeddings.
5. **Database Storage:** Stores metadata and embeddings for processed images.
6. **Matching Engine:** Calculates cosine similarity between post and image embeddings.
7. **Mismatch Guard:** Checks similarity, confidence, subject, and category compatibility.
8. **Results API:** Returns ranked suggestions and explanations.

## 6. Image Metadata Structure

Each processed image has structured metadata containing information such as its subject, category, caption, and visual attributes.

Example:

```json
{
  "image_filename": "fox_1.jpg",
  "subject": "red fox",
  "category": "red_fox",
  "description": "A red fox standing on snow, shown in side view.",
  "attributes": {
    "coat": "orange fur",
    "pose": "standing",
    "setting": "snow"
  },
  "confidence": null,
  "metadata_source": "manual_visual_review",
  "model": null
}
```

The metadata is validated before being used by the matching system.

The local metadata workflow uses manually reviewed descriptions rather than requiring a remote vision model.

## 7. Embedding Generation

The project uses:

**Model:** `sentence-transformers/all-mpnet-base-v2`

This model converts text into numerical vectors representing semantic meaning.

For example:

- Image description: "A red fox standing in a forest."
- Post content: "A red fox spotted in the forest."

The system generates embeddings for both descriptions and compares them.

Each embedding contains 768 numerical dimensions.

Only the eight selected images receive stored embeddings. Post embeddings are generated locally when matching posts.

## 8. Matching Algorithm

The matching engine uses cosine similarity to compare post embeddings with image embeddings.

The cosine similarity formula is:

\[
\operatorname{cosine}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

The result represents the similarity between two embedding vectors.

### Matching rules

- Only valid and compatible embeddings are compared.
- The query image is excluded from its own suggestions when using image-to-image matching.
- Similarity scores are retained at full precision for threshold comparison.
- Suggestions are sorted in descending order of raw similarity.
- A configurable threshold determines whether a candidate passes the similarity check.
- Metadata and species compatibility are checked by the mismatch guard.
- Rejected suggestions remain visible with their rejection reasons.

### Current threshold configuration

| Parameter | Value |
|---|---:|
| Similarity threshold | 0.65 |
| Low confidence threshold | 0.50 |
| Embedding dimensions | 768 |

The threshold is configurable through the environment. It should be evaluated against labeled examples before being treated as a final production-quality value.

## 9. Mismatch Guard

The mismatch guard prevents semantically similar but incorrect images from being accepted.

For example, a wolf and a red fox may both appear in woodland environments, but they are different animal subjects.

The guard checks:

1. Candidate processing status.
2. Classification confidence, when available.
3. Required metadata fields.
4. Attribute structure and validity.
5. Similarity threshold.
6. Subject and species compatibility.
7. Category compatibility.
8. Incompatible metadata attributes.

### Example

**Post:** Red Fox in the Forest

**Candidate 1:** Red fox standing on snow.

Result: Accepted if the similarity and metadata checks pass.

**Candidate 2:** Gray-brown wolf standing in woodland.

Result: Rejected because the expected subject is a red fox but the candidate subject is a wolf.

The rejection is accompanied by a human-readable explanation.

## 10. API Endpoints

The FastAPI backend exposes endpoints for image registration, processing, matching, posts, and suggestion review.

The main endpoints include:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check API health |
| GET | `/images` | Retrieve registered images |
| POST | `/jobs/image-processing` | Start image processing |
| GET | `/jobs/{job_id}` | Check background job status |
| GET | `/images/{image_id}/similar` | Find similar images |
| POST | `/posts` | Create a post |
| GET | `/posts` | Retrieve posts |
| GET | `/posts/{post_id}` | Retrieve a particular post |
| GET | `/posts/{post_id}/images` | Retrieve ranked image suggestions |
| POST | `/suggestions/{suggestion_id}/approve` | Approve a suggestion |
| POST | `/suggestions/{suggestion_id}/reject` | Reject a suggestion |

The interactive API documentation is available at:

`http://localhost:8000/docs`

Use the actual endpoint definitions in the running application as the final reference if any route differs.

## 11. Sample Matching Output

The following example illustrates the response for a red fox post using the observed similarity scores.

### Request

```http
GET /posts/7/images
```

### Response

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

The sample demonstrates that:

- Suggestions are sorted by similarity score.
- The red fox images pass the 0.65 threshold.
- Wolf and dog candidates are rejected by the mismatch guard.
- The overall response is `matched` because accepted suggestions exist.
- Rejected candidates remain available for inspection.

**Note:** This is an illustrative assembled response using the observed scores and the updated guard order. Capture the actual API response after rebuilding the Docker API container before using it as submission evidence.

### No-match response

When no candidate satisfies the matching requirements, the API returns:

```json
{
  "status": "no_match",
  "suggestions": [
    {
      "image_id": 32,
      "filename": "wolf_1.jpg",
      "path": "wolf/wolf_1.jpg",
      "similarity_score": 0.5421580259496088,
      "accepted": false,
      "reason": "Similarity is below the configured threshold."
    }
  ],
  "reason": "No candidate met the matching requirements."
}
```

The example is illustrative. Actual rejection reasons depend on the candidate metadata and guard checks.

## 12. Post Matching Workflow

Posts can be created and retrieved through the API.

The matching workflow is:

1. Create a post using `POST /posts`.
2. Store its title and content in PostgreSQL.
3. Generate a local embedding for the post text.
4. Retrieve compatible image embeddings.
5. Calculate cosine similarity.
6. Sort candidates by similarity.
7. Apply the mismatch guard.
8. Return accepted and rejected suggestions with explanations.

The primary matching endpoint is:

```http
GET /posts/{post_id}/images
```

## 13. Results Page

The project includes a results page at:

`src/static/results.html`

It displays matching information returned by the backend, including:

- Image filename.
- Image path.
- Cosine similarity score.
- Accepted or rejected status.
- Rejection reason, when applicable.

The page presents the matching results without changing the underlying similarity calculations.

## 14. Database Design

PostgreSQL stores the image catalog, metadata, embeddings, posts, background jobs, and suggestions.

The main database tables include:

| Table | Purpose |
|---|---|
| `images` | Stores registered image records and metadata |
| `posts` | Stores post titles, content, and embeddings |
| `jobs` | Tracks background image-processing jobs |
| `suggestions` | Stores ranked image suggestions and review information |

The image and post embeddings are stored as database fields rather than requiring a separate vector database.

The project uses SQLAlchemy for database access.

## 15. Repository Structure

```text
AI-Image-Relevance/
│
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

## 16. Installation and Setup

### Prerequisites

Install the following:

- Python 3.11 or compatible project version.
- Docker Desktop.
- Git.
- GitHub account.

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AI-Image-Relevance
```

Replace the repository URL with your actual GitHub repository URL.

### Step 2: Configure environment variables

Create a local `.env` file from the example:

```powershell
Copy-Item .env.example .env
```

Update the environment variables if necessary.

Do not commit the `.env` file to GitHub.

### Step 3: Start the application

```bash
docker compose up -d --build
```

This starts the FastAPI application and PostgreSQL database.

### Step 4: Check application health

```bash
curl http://localhost:8000/health
```

Expected result: a successful health response.

### Step 5: Open API documentation

Visit:

```text
http://localhost:8000/docs
```

Use Swagger UI to test the available endpoints.

### Step 6: Verify image registration

```bash
curl "http://localhost:8000/images?limit=10"
```

Verify that the catalog is registered.

### Step 7: Run automated tests

If the test dependencies are installed:

```bash
pytest -v
```

### Useful Docker commands

Check running containers:

```bash
docker compose ps
```

View API logs:

```bash
docker compose logs --tail=100 api
```

View database logs:

```bash
docker compose logs --tail=100 db
```

Stop the application:

```bash
docker compose down
```

Stopping the containers does not delete the database volume.

## 17. Validation and Testing

The project includes automated tests for the main application workflows.

The validation areas include:

- Image registration and duplicate-path handling.
- Offline metadata loading and validation.
- Image-processing job behavior.
- Embedding generation and storage.
- Cosine similarity calculation.
- Similarity threshold comparison without rounding.
- Descending similarity ranking.
- Query-image exclusion for image-to-image matching.
- Compatible embedding checks.
- Subject and species mismatch rejection.
- API response structure.
- Results page rendering.

### Important behavioral checks

| Test | Expected result |
|---|---|
| Register the image corpus | 41 images registered |
| Process selected images | 8 images embedded |
| Check remaining images | 33 remain unembedded |
| Match red fox post | Fox candidates rank above wolves and dogs |
| Compare fox with wolf | Wolf rejected |
| Compare fox with dog | Dog rejected |
| Use unrelated post | No confident match when no candidate passes |
| Inspect suggestions | Scores sorted in descending order |

Only mark a test as passed after confirming its actual execution output.

## 18. Matching Evaluation

A labeled evaluation dataset is not currently included in the repository.

The intended evaluation dataset contains at least 10 posts, with one expected correct image ID for each post.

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

The planned evaluation command is:

```bash
python -m src.evaluate_matching \
  --dataset evaluation/examples.json
```

The evaluation measures top-1 precision:

\[
\text{Top-1 Precision} =
\frac{\text{Correct first suggestions}}
{\text{Total evaluated posts}}
\times 100
\]

No precision percentage is claimed until the labeled dataset is prepared and the evaluation script has actually been run.

## 19. Future Enhancements

Possible future improvements include:

- Processing additional registered images.
- Adding a labeled evaluation dataset and automated precision reporting.
- Improving metadata coverage and validation.
- Adding more comprehensive automated matching tests.
- Supporting optional vision-model integrations.
- Adding near-duplicate image detection.
- Improving review and approval workflows.

## 20. Conclusion

AI Image Relevance demonstrates an offline-first image matching system that combines structured metadata, local semantic embeddings, cosine similarity, and a mismatch guard.

The application registers a complete image catalog while processing only a selected subset. It ranks candidate images based on semantic similarity and rejects incompatible subjects with understandable explanations.

The project demonstrates how a backend service can provide explainable image recommendations using FastAPI, PostgreSQL, Docker, and locally generated embeddings without requiring an external image-analysis API for its default workflow.
