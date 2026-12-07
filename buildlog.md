# FlyRank Build and Runtime Log

Chronological summary of the recent Docker Compose, API, and image-processing
job verification. Timestamps shown from container logs are UTC. No API keys or
other secret values are recorded here.

## 2026-10-04

### Gemini structured-response compatibility

- An image-processing request failed because Gemini Developer API rejected the
  generated response schema's `additionalProperties` fields with HTTP 400.
- The structured response schema was adjusted to omit those unsupported schema
  fields while keeping application-side validation.
- A subsequent real-image diagnostic request returned structured analysis.

### Job 39: mixed success and item failure

- `POST /jobs/image-processing` returned `202 Accepted`.
- The job selected three pending image records.
- Two valid corpus images were analyzed and saved; one missing-file item failed
  after three attempts.
- Final job state: `completed`, 2 processed, 1 failed.
- The API continued to the image after the failed item.
- Temporary test rows and the test job were removed; prior pending statuses
  were restored.

### Job 40: intermittent processing failures

- `POST /jobs/image-processing` returned `202 Accepted` for three test records.
- The missing-file record failed after three attempts, as expected.
- A second valid corpus image also encountered `ImageProcessingError` on all
  three attempts during that run.
- Final job state: `completed`, 1 processed, 2 failed.
- A separate direct Gemini request for the affected corpus path succeeded.
- Test records were removed and prior pending statuses were restored.

### Job 41: single-image Compose verification

- A one-image job was started through the public API.
- Final job state: `completed`, 1 processed, 0 failed.
- `GET /jobs/41` and `GET /images/48` returned `200 OK`.
- Gemini's structured result was persisted to PostgreSQL and verified by
  reading the records back.
- The temporary image record and job were removed.

### Jobs 42 and 43: reliability checks

- A database-backed mocked job confirmed that one simulated item failure was
  attempted three times, counted as failed, and did not stop later items.
- Final mocked job counters: 2 processed, 1 failed.
- A simulated job-level exception resulted in persisted status `failed` and a
  completion timestamp.
- Temporary verification records were removed.

### Jobs 44-53: empty pending selections

- The database later contained no pending images when these jobs were created;
  each job completed with zero items.
- PostgreSQL contained three image records at the time of inspection:
  - IDs 2 and 4: `failed`, with no local path.
  - ID 38: `processed`.
- A later image creation request added ID 52 with the same filename as an
  existing corpus image. Job 47 processed ID 52 successfully.
- Job 53 was then created with zero items because ID 52 was already processed.

### Latest duplicate-filename diagnosis

- A subsequent `POST /images` created ID 53 as `pending`, with a valid local
  path.
- `GET /images` showed both ID 52 (`processed`) and ID 53 (`pending`) with the
  same filename.
- Recent API logs showed the job request before the latest image creation.
- Conclusion: the new record was not changed by `POST /images`; the processed
  result belonged to the older duplicate record. To process ID 53, start a new
  job after its creation and retrieve it by its ID.

## Runtime checks

- Docker Compose API and PostgreSQL services were observed running and healthy.
- `/health` returned `200 OK`.
- `/docs` returned `200 OK`.
- Unknown job IDs returned `404 Not Found`.
- `DATABASE_URL` and `GEMINI_API_KEY` were confirmed present inside the API
  container without printing their values.
