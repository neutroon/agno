"""Entity memory saves against a real Postgres: atomic per note.

Runs the store's tools concurrently (threads for the sync db, asyncio tasks for
the async one) on one note and checks no fact is lost, that a save never brings
back a note deleted meanwhile, and that two runs creating the same new note
merge. Uses the pgvector container from ./cookbook/scripts/run_pgvector.sh by
default; set AGNO_TEST_PG_URL (a ``postgresql+psycopg://`` URL) to point
elsewhere.
"""

import asyncio
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, List

import pytest

from agno.learn.config import EntityMemoryConfig
from agno.learn.stores.entity_memory import EntityMemoryStore

SYNC_DB_URL = os.getenv("AGNO_TEST_PG_URL", "postgresql+psycopg://ai:ai@localhost:5532/ai")
ASYNC_DB_URL = SYNC_DB_URL.replace("postgresql+psycopg://", "postgresql+psycopg_async://")
WORKERS = 12


def _postgres_reachable() -> bool:
    try:
        from sqlalchemy import create_engine, text

        engine = create_engine(SYNC_DB_URL)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        engine.dispose()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _postgres_reachable(), reason="postgres not reachable")


@pytest.fixture
def namespace():
    return f"test_atomic_{uuid.uuid4().hex[:8]}"


@pytest.fixture
def db(namespace):
    from agno.db.postgres import PostgresDb

    db = PostgresDb(db_url=SYNC_DB_URL)
    yield db
    for row in db.get_learnings(learning_type="entity_memory", namespace=namespace, limit=500):
        db.delete_learning(row["learning_id"])


@pytest.fixture
def store(db, namespace):
    return EntityMemoryStore(config=EntityMemoryConfig(db=db, namespace=namespace))


def _live(store: EntityMemoryStore, entity_id: str, entity_type: str = "project") -> List[str]:
    entity = store.get(entity_id=entity_id, entity_type=entity_type)
    assert entity is not None
    return sorted(str(f["content"]) for f in entity.live_facts())


def _in_threads(fn: Callable[[int], Any]) -> List[Any]:
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return list(pool.map(fn, range(WORKERS)))


class TestSync:
    def test_concurrent_saves_keep_every_fact(self, store):
        store.remember_about(entity="radar", entity_type="project", facts=["base"])
        _in_threads(lambda i: store.remember_about(entity="radar", entity_type="project", facts=[f"fact {i}"]))
        assert _live(store, "radar") == sorted(["base"] + [f"fact {i}" for i in range(WORKERS)])

    def test_concurrent_creation_of_a_new_note_merges(self, store, db, namespace):
        _in_threads(lambda i: store.remember_about(entity="comet", entity_type="project", facts=[f"fact {i}"]))
        assert _live(store, "comet") == sorted(f"fact {i}" for i in range(WORKERS))
        assert len(db.get_learnings(learning_type="entity_memory", namespace=namespace)) == 1

    def test_save_after_delete_does_not_resurrect(self, store, db, namespace):
        store.remember_about(entity="radar", entity_type="project", facts=["base"])
        real_modify = db.modify_learning

        def delete_then_modify(id, modify):
            db.delete_learning(id)
            return real_modify(id, modify)

        db.modify_learning = delete_then_modify  # the delete lands between the run's read and its write
        message = store.remember_about(entity="radar", entity_type="project", facts=["too late"])
        assert "no longer exists" in message
        assert store.get(entity_id="radar", entity_type="project") is None
        assert db.get_learnings(learning_type="entity_memory", namespace=namespace) == []

    def test_concurrent_links_keep_every_edge(self, store):
        store.remember_about(entity="radar", entity_type="project")
        _in_threads(lambda i: store.link_entities(entity="radar", relation="uses", related_entity=f"tool {i}"))
        radar = store.get(entity_id="radar", entity_type="project")
        assert radar is not None
        assert len(radar.relationships) == WORKERS

    def test_modify_learning_never_inserts(self, db):
        assert db.modify_learning(id=f"missing-{uuid.uuid4().hex}", modify=lambda c: {"x": 1}) is None

    def test_create_learning_does_not_overwrite(self, db, namespace):
        lid = f"entity_test_{uuid.uuid4().hex}"
        kwargs = dict(learning_type="entity_memory", namespace=namespace, entity_id="e", entity_type="t")
        assert db.create_learning(id=lid, content={"v": 1}, **kwargs) is True
        assert db.create_learning(id=lid, content={"v": 2}, **kwargs) is False
        assert db.modify_learning(id=lid, modify=lambda c: {**c, "w": 3}) == {"v": 1, "w": 3}
        assert db.modify_learning(id=lid, modify=lambda c: None) == {"v": 1, "w": 3}


@pytest.fixture
async def adb(namespace):
    from agno.db.postgres import AsyncPostgresDb

    db = AsyncPostgresDb(db_url=ASYNC_DB_URL)
    yield db
    for row in await db.get_learnings(learning_type="entity_memory", namespace=namespace, limit=500):
        await db.delete_learning(row["learning_id"])


@pytest.fixture
def astore(adb, namespace):
    return EntityMemoryStore(config=EntityMemoryConfig(db=adb, namespace=namespace))


async def _alive(store: EntityMemoryStore, entity_id: str) -> List[str]:
    entity = await store.aget(entity_id=entity_id, entity_type="project")
    assert entity is not None
    return sorted(str(f["content"]) for f in entity.live_facts())


@pytest.mark.asyncio
class TestAsync:
    async def test_concurrent_saves_keep_every_fact(self, adb, namespace, astore):
        await astore.aremember_about(entity="radar", entity_type="project", facts=["base"])
        # One store per task: the store's in-process write lock would otherwise serialise
        # the tasks, and this test is about the database.
        stores = [EntityMemoryStore(config=EntityMemoryConfig(db=adb, namespace=namespace)) for _ in range(WORKERS)]
        await asyncio.gather(
            *[
                s.aremember_about(entity="radar", entity_type="project", facts=[f"fact {i}"])
                for i, s in enumerate(stores)
            ]
        )
        assert await _alive(astore, "radar") == sorted(["base"] + [f"fact {i}" for i in range(WORKERS)])

    async def test_concurrent_creation_of_a_new_note_merges(self, adb, namespace, astore):
        stores = [EntityMemoryStore(config=EntityMemoryConfig(db=adb, namespace=namespace)) for _ in range(WORKERS)]
        await asyncio.gather(
            *[
                s.aremember_about(entity="comet", entity_type="project", facts=[f"fact {i}"])
                for i, s in enumerate(stores)
            ]
        )
        assert await _alive(astore, "comet") == sorted(f"fact {i}" for i in range(WORKERS))
        assert len(await adb.get_learnings(learning_type="entity_memory", namespace=namespace)) == 1

    async def test_save_after_delete_does_not_resurrect(self, adb, namespace, astore):
        await astore.aremember_about(entity="radar", entity_type="project", facts=["base"])
        real_modify = adb.modify_learning

        async def delete_then_modify(id, modify):
            await adb.delete_learning(id)
            return await real_modify(id, modify)

        adb.modify_learning = delete_then_modify
        message = await astore.aremember_about(entity="radar", entity_type="project", facts=["too late"])
        assert "no longer exists" in message
        assert await astore.aget(entity_id="radar", entity_type="project") is None

    async def test_concurrent_links_keep_every_edge(self, adb, namespace, astore):
        await astore.aremember_about(entity="radar", entity_type="project")
        stores = [EntityMemoryStore(config=EntityMemoryConfig(db=adb, namespace=namespace)) for _ in range(WORKERS)]
        await asyncio.gather(
            *[
                s.alink_entities(entity="radar", relation="uses", related_entity=f"tool {i}")
                for i, s in enumerate(stores)
            ]
        )
        radar = await astore.aget(entity_id="radar", entity_type="project")
        assert radar is not None
        assert len(radar.relationships) == WORKERS
