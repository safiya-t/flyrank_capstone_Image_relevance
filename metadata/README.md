# Offline image metadata

Offline processing selects pending images that have a matching JSON file.
Mirror each selected image's relative path under `images/`, changing the
extension to `.json`. For example:

```text
images/animals/wolf.jpg
metadata/animals/wolf.json
```

Use the exact image filename in `image_filename`. The loader rejects invalid
JSON, mismatched filenames, and unsupported field structures. Pending images
without a matching JSON are not selected and remain registered as pending.
Invalid JSON files are selected, marked failed once, and do not stop processing
the other selected images.

## Metadata JSON schema

Required fields:

- `image_filename`: exact basename of the matching image.
- `category`: non-empty category text.
- `description` or `caption`: non-empty description.
- `subject`, or a non-empty `objects` list from which the first object is used.

Optional fields:

- `attributes`: a list of `{ "name": "...", "value": "..." }` objects, a
  string-to-string object, or a list of strings.
- `objects` and `tags`: lists of non-empty strings. They are used to derive a
  subject and embedding attributes where applicable.
- `confidence`: a numeric value from 0 to 1, or `null` when the generator did
  not provide a meaningful score. Do not invent a score.
- `metadata_source`: source label, such as `gemini_chat_offline`.
- `model`: the actual generating model name when known; otherwise omit it or
  set it to `null`.

Example:

```json
{
  "image_filename": "wolf.jpg",
  "subject": "wolf",
  "category": "animals",
  "description": "A wolf standing in a forest.",
  "objects": ["wolf", "trees"],
  "tags": ["animal", "forest"],
  "attributes": [
    { "name": "setting", "value": "forest" },
    { "name": "composition", "value": "full body" }
  ],
  "confidence": null,
  "metadata_source": "gemini_chat_offline",
  "model": "gemini-2.5-flash"
}
```

## Selected images in this project

Eight metadata files are currently included:

```text
images/wolf/wolf_1.jpg       -> metadata/wolf/wolf_1.json
images/cat/cat_1.jpg         -> metadata/cat/cat_1.json
images/cat/cat_2.jpg         -> metadata/cat/cat_2.json
images/Dog/Dog_1.jpg         -> metadata/Dog/Dog_1.json
images/Dog/dog_2.jpg       -> metadata/Dog/dog_2.json
images/red_fox/fox_1.jpg     -> metadata/red_fox/fox_1.json
images/red_fox/fox_2.jpg   -> metadata/red_fox/fox_2.json
images/wolf/wolf_2.jpg     -> metadata/wolf/wolf_2.json
```

These eight images provide two red foxes, two wolves, two cats, and two dogs. The
descriptions were made by visual review, so their `metadata_source` is
`manual_visual_review`, the generating `model` is `null`, and confidence is
unknown (`null`). Add another matching JSON only when you want that image
included in a later offline processing job.

Offline mode (`VISION_MODE=offline`, `EMBEDDING_MODE=local`) does not call
Gemini. The first local embedding run downloads
`sentence-transformers/all-mpnet-base-v2`; Docker Compose stores its weights in
the `huggingface_cache` volume for later use. Once downloaded, embedding
inference runs locally.
