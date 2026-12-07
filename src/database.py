import os
from collections.abc import Generator

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from src.models import Base

load_dotenv()

database_url = os.getenv("DATABASE_URL")
if not database_url:
    raise RuntimeError("DATABASE_URL must be set in the environment or .env file")

engine = create_engine(database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def create_tables() -> None:
    Base.metadata.create_all(bind=engine)
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                ALTER TABLE images
                    ADD COLUMN IF NOT EXISTS source_url TEXT,
                    ADD COLUMN IF NOT EXISTS local_path TEXT,
                    ADD COLUMN IF NOT EXISTS subject VARCHAR(255),
                    ADD COLUMN IF NOT EXISTS category VARCHAR(255),
                    ADD COLUMN IF NOT EXISTS attributes JSONB NOT NULL DEFAULT '{}'::jsonb,
                    ADD COLUMN IF NOT EXISTS embedding DOUBLE PRECISION[],
                    ADD COLUMN IF NOT EXISTS embedding_model VARCHAR(150),
                    ADD COLUMN IF NOT EXISTS embedding_status VARCHAR(20) NOT NULL DEFAULT 'not_started',
                    ADD COLUMN IF NOT EXISTS embedding_failure_reason VARCHAR(100),
                    ADD COLUMN IF NOT EXISTS caption TEXT,
                    ADD COLUMN IF NOT EXISTS confidence FLOAT,
                    ADD COLUMN IF NOT EXISTS processing_attempt_count INTEGER NOT NULL DEFAULT 0,
                    ADD COLUMN IF NOT EXISTS processing_completed_at TIMESTAMPTZ,
                    ADD COLUMN IF NOT EXISTS processing_model VARCHAR(100),
                    ADD COLUMN IF NOT EXISTS metadata_source VARCHAR(100),
                    ADD COLUMN IF NOT EXISTS failure_reason VARCHAR(100),
                    ADD COLUMN IF NOT EXISTS prompt_tokens INTEGER,
                    ADD COLUMN IF NOT EXISTS candidate_tokens INTEGER,
                    ADD COLUMN IF NOT EXISTS thoughts_tokens INTEGER,
                    ADD COLUMN IF NOT EXISTS tool_use_prompt_tokens INTEGER,
                    ADD COLUMN IF NOT EXISTS total_tokens INTEGER,
                    ADD COLUMN IF NOT EXISTS estimated_cost_usd NUMERIC(20, 12),
                    ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                """
            )
        )
        connection.execute(
            text(
                """
                ALTER TABLE posts
                    ADD COLUMN IF NOT EXISTS embedding DOUBLE PRECISION[],
                    ADD COLUMN IF NOT EXISTS embedding_model VARCHAR(150)
                """
            )
        )
        connection.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS suggestions (
                    id SERIAL PRIMARY KEY,
                    post_id INTEGER NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
                    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
                    similarity_score DOUBLE PRECISION NOT NULL,
                    accepted BOOLEAN NOT NULL,
                    reason TEXT,
                    decision VARCHAR(20),
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    CONSTRAINT ck_suggestions_decision
                        CHECK (decision IS NULL OR decision IN ('approved', 'rejected'))
                );
                CREATE INDEX IF NOT EXISTS ix_suggestions_post_id
                    ON suggestions(post_id);
                CREATE INDEX IF NOT EXISTS ix_suggestions_image_id
                    ON suggestions(image_id);
                CREATE UNIQUE INDEX IF NOT EXISTS ix_suggestions_post_image
                    ON suggestions(post_id, image_id);
                """
            )
        )
        connection.execute(
            text(
                """
                UPDATE images
                SET embedding_model = 'gemini-embedding-001'
                WHERE embedding IS NOT NULL AND embedding_model IS NULL
                """
            )
        )
        connection.execute(
            text(
                """
                ALTER TABLE images
                    ALTER COLUMN failure_reason TYPE TEXT,
                    ALTER COLUMN embedding_failure_reason TYPE TEXT
                """
            )
        )
        connection.execute(
            text(
                """
                DO $$
                BEGIN
                    IF NOT EXISTS (
                        SELECT 1 FROM pg_constraint
                        WHERE conname = 'ck_images_embedding_dimension'
                          AND conrelid = 'images'::regclass
                    ) THEN
                        ALTER TABLE images
                        ADD CONSTRAINT ck_images_embedding_dimension
                        CHECK (
                            embedding IS NULL OR
                            (array_ndims(embedding) = 1 AND cardinality(embedding) = 768)
                        );
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM pg_constraint
                        WHERE conname = 'ck_images_embedding_status'
                          AND conrelid = 'images'::regclass
                    ) THEN
                        ALTER TABLE images
                        ADD CONSTRAINT ck_images_embedding_status
                        CHECK (embedding_status IN ('not_started', 'embedded', 'failed'));
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM pg_constraint
                        WHERE conname = 'ck_images_embedding_presence'
                          AND conrelid = 'images'::regclass
                    ) THEN
                        ALTER TABLE images
                        ADD CONSTRAINT ck_images_embedding_presence
                        CHECK (embedding_status != 'embedded' OR embedding IS NOT NULL);
                    END IF;
                    IF EXISTS (
                        SELECT 1 FROM pg_constraint
                        WHERE conname = 'ck_images_embedding_processed'
                          AND conrelid = 'images'::regclass
                          AND pg_get_constraintdef(oid) NOT LIKE '%completed%'
                    ) THEN
                        ALTER TABLE images
                        DROP CONSTRAINT ck_images_embedding_processed;
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM pg_constraint
                        WHERE conname = 'ck_images_embedding_processed'
                          AND conrelid = 'images'::regclass
                    ) THEN
                        ALTER TABLE images
                        ADD CONSTRAINT ck_images_embedding_processed
                        CHECK (
                            embedding IS NULL OR status IN ('completed', 'processed')
                        );
                    END IF;
                END
                $$;
                """
            )
        )
        connection.execute(
            text(
                """
                DO $$
                BEGIN
                    IF NOT EXISTS (
                        SELECT 1 FROM pg_constraint
                        WHERE conname = 'ck_images_processing_attempt_count'
                          AND conrelid = 'images'::regclass
                    ) THEN
                        ALTER TABLE images
                        ADD CONSTRAINT ck_images_processing_attempt_count
                        CHECK (processing_attempt_count >= 0);
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM pg_constraint
                        WHERE conname = 'ck_images_token_counts'
                          AND conrelid = 'images'::regclass
                    ) THEN
                        ALTER TABLE images
                        ADD CONSTRAINT ck_images_token_counts
                        CHECK (
                            (prompt_tokens IS NULL OR prompt_tokens >= 0) AND
                            (candidate_tokens IS NULL OR candidate_tokens >= 0) AND
                            (thoughts_tokens IS NULL OR thoughts_tokens >= 0) AND
                            (tool_use_prompt_tokens IS NULL OR tool_use_prompt_tokens >= 0) AND
                            (total_tokens IS NULL OR total_tokens >= 0)
                        );
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM pg_constraint
                        WHERE conname = 'ck_images_estimated_cost'
                          AND conrelid = 'images'::regclass
                    ) THEN
                        ALTER TABLE images
                        ADD CONSTRAINT ck_images_estimated_cost
                        CHECK (estimated_cost_usd IS NULL OR estimated_cost_usd >= 0);
                    END IF;
                END
                $$;
                """
            )
        )
        connection.execute(
            text(
                """
                DO $$
                BEGIN
                    IF EXISTS (
                        SELECT 1
                        FROM pg_constraint
                        WHERE conname = 'ck_images_status'
                          AND conrelid = 'images'::regclass
                          AND pg_get_constraintdef(oid) NOT LIKE '%completed%'
                    ) THEN
                        ALTER TABLE images DROP CONSTRAINT ck_images_status;
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM pg_constraint
                        WHERE conname = 'ck_images_status'
                          AND conrelid = 'images'::regclass
                    ) THEN
                        ALTER TABLE images
                        ADD CONSTRAINT ck_images_status
                        CHECK (
                            status IN (
                                'pending', 'processing', 'completed', 'processed',
                                'flagged', 'failed'
                            )
                        );
                    END IF;
                END
                $$;
                """
            )
        )
        connection.execute(
            text(
                """
                DO $$
                BEGIN
                    IF NOT EXISTS (
                        SELECT 1
                        FROM pg_constraint
                        WHERE conname = 'ck_images_confidence'
                          AND conrelid = 'images'::regclass
                    ) THEN
                        ALTER TABLE images
                        ADD CONSTRAINT ck_images_confidence
                        CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1));
                    END IF;
                END
                $$;
                """
            )
        )


def get_db() -> Generator[Session, None, None]:
    database = SessionLocal()
    try:
        yield database
    finally:
        database.close()
