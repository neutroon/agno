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

    def test_harbor_row_with_a_foreign_id_is_remembered_forgotten_and_linked(self, store, db, namespace):
        store.remember_about(entity="Harbor", entity_type="company", facts=["seed"])
        (row,) = db.get_learnings(learning_type="entity_memory", namespace=namespace)
        foreign_id = f"harbor_co_{namespace}"
        db.delete_learning(row["learning_id"])
        db.upsert_learning(
            id=foreign_id,
            learning_type="entity_memory",
            namespace=namespace,
            entity_id="harbor",
            entity_type="company",
            content=row["content"],
        )
        assert "no longer exists" not in store.remember_about(entity="Harbor", entity_type="company", facts=["new"])
        assert _live(store, "harbor", "company") == ["new", "seed"]
        assert store.link_entities(entity="Harbor", relation="uses", related_entity="rust").startswith("Linked")
        assert "Retired fact" in store.forget(entity="Harbor", fact="seed")
        ids = {r["learning_id"] for r in db.get_learnings(learning_type="entity_memory", namespace=namespace)}
        assert foreign_id in ids and len(ids) == 2
        harbor = db.get_learning_by_id(foreign_id)
        assert harbor is not None
        assert [r["entity_id"] for r in harbor["content"]["relationships"]] == ["rust"]
        assert [f["content"] for f in harbor["content"]["facts"] if not f.get("superseded_at")] == ["new"]

    def test_concurrent_type_upgrade_keeps_every_fact(self, store, db, namespace):
        store.link_entities(entity="radar", relation="uses", related_entity="rust")
        results = _in_threads(
            lambda i: store.remember_about(entity="rust", entity_type="language", facts=[f"fact {i}"])
        )
        assert all("no longer exists" not in r and "Failed" not in r for r in results), results
        assert _live(store, "rust", "language") == sorted(f"fact {i}" for i in range(WORKERS))
        rows = db.get_learnings(learning_type="entity_memory", namespace=namespace, entity_id="rust")
        assert [r["entity_type"] for r in rows] == ["language"]
        radar = store.get(entity_id="radar", entity_type="unknown")
        assert radar is not None and [r["entity_type"] for r in radar.relationships] == ["language"]

    def test_type_upgrade_of_a_deleted_note_does_not_resurrect(self, store, db, namespace):
        store.link_entities(entity="radar", relation="uses", related_entity="rust")
        real_move = db.move_learning

        def delete_then_move(old_id, **kwargs):
            db.delete_learning(old_id)
            return real_move(old_id=old_id, **kwargs)

        db.move_learning = delete_then_move
        message = store.remember_about(entity="rust", entity_type="language", facts=["fast"])
        assert "no longer exists" in message
        assert db.get_learnings(learning_type="entity_memory", namespace=namespace, entity_id="rust") == []

    def test_link_whose_target_is_deleted_after_the_source_commit_leaves_no_edge(self, store, db, namespace):
        store.remember_about(entity="radar", entity_type="project", facts=["base"])
        store.remember_about(entity="sara", entity_type="person")
        real_modify = db.modify_learning
        calls = []

        def delete_target_on_second_call(id, modify):
            calls.append(id)
            if len(calls) == 2:
                db.delete_learning(id)
            return real_modify(id=id, modify=modify)

        db.modify_learning = delete_target_on_second_call
        message = store.link_entities(entity="radar", relation="owned_by", related_entity="sara")
        db.modify_learning = real_modify
        assert "no longer exists" in message and "taken back" in message
        radar = store.get(entity_id="radar", entity_type="project")
        assert radar is not None and radar.relationships == []
        assert _live(store, "radar") == ["base"]

    def test_contended_link_target_keeps_every_edge(self, store):
        store.remember_about(entity="hub", entity_type="project")
        _in_threads(lambda i: store.link_entities(entity=f"tool {i}", relation="part_of", related_entity="hub"))
        hub = store.get(entity_id="hub", entity_type="project")
        assert hub is not None and len(hub.relationships) == WORKERS

    def test_move_learning_merges_into_an_existing_row_and_aborts_cleanly(self, db, namespace):
        old_id, new_id = f"old_{uuid.uuid4().hex}", f"new_{uuid.uuid4().hex}"
        kwargs = dict(learning_type="entity_memory", namespace=namespace, entity_id="e", entity_type="t")
        db.create_learning(id=old_id, content={"a": 1}, **kwargs)
        assert db.move_learning(old_id=old_id, new_id=new_id, modify=lambda old, new: None, **kwargs) is None
        assert db.get_learning_by_id(old_id) is not None and db.get_learning_by_id(new_id) is None
        merged = db.move_learning(old_id=old_id, new_id=new_id, modify=lambda old, new: {**old, "new": new}, **kwargs)
        assert merged == {"a": 1, "new": None}
        assert db.get_learning_by_id(old_id) is None
        db.create_learning(id=old_id, content={"b": 2}, **kwargs)
        merged = db.move_learning(old_id=old_id, new_id=new_id, modify=lambda old, new: {**old, **new}, **kwargs)
        assert merged == {"b": 2, "a": 1, "new": None}
        assert db.move_learning(old_id="missing", new_id=new_id, modify=lambda o, n: {}, **kwargs) is None

    def test_move_learning_survives_the_existing_target_vanishing_before_it_is_locked(self, db, namespace):
        from sqlalchemy import event

        old_id, new_id = f"old_{uuid.uuid4().hex}", f"new_{uuid.uuid4().hex}"
        kwargs = dict(learning_type="entity_memory", namespace=namespace, entity_id="e", entity_type="t")
        db.create_learning(id=old_id, content={"a": 1}, **kwargs)
        db.create_learning(id=new_id, content={"b": 2}, **kwargs)
        table = db._get_table(table_type="learnings")
        fired = []

        def delete_target_before_the_lock(conn, cursor, statement, params, context, executemany):
            if not fired and "FOR UPDATE" in statement and new_id in str(params):
                fired.append(True)
                with db.db_engine.begin() as other:
                    other.execute(table.delete().where(table.c.learning_id == new_id))

        event.listen(db.db_engine, "before_cursor_execute", delete_target_before_the_lock)
        try:
            merged = db.move_learning(
                old_id=old_id, new_id=new_id, modify=lambda old, new: {**old, "new": new}, **kwargs
            )
        finally:
            event.remove(db.db_engine, "before_cursor_execute", delete_target_before_the_lock)
        assert fired
        # The target was re-created empty, so the move wrote to a row it holds; nothing was lost.
        assert merged == {"a": 1, "new": None}
        assert db.get_learning_by_id(new_id)["content"] == {"a": 1, "new": None}
        assert db.get_learning_by_id(old_id) is None

    def test_link_while_a_sibling_upgrades_the_far_end(self, store, db, namespace):
        store.link_entities(entity="Alice", relation="knows", related_entity="Harbor")
        sibling = EntityMemoryStore(config=EntityMemoryConfig(db=db, namespace=namespace))
        real_resolve = store._resolve_for_link
        calls = []

        def resolve_then_upgrade(entity, **kw):
            out = real_resolve(entity, **kw)
            calls.append(entity)
            if len(calls) == 2:
                sibling.remember_about(entity="Harbor", entity_type="company", facts=["ships boats"])
            return out

        store._resolve_for_link = resolve_then_upgrade
        message = store.link_entities(entity="Bob", relation="works_at", related_entity="Harbor")
        assert message.startswith("Linked"), message
        rows = db.get_learnings(learning_type="entity_memory", namespace=namespace, entity_id="harbor")
        assert [r["entity_type"] for r in rows] == ["company"]
        bob = store.get(entity_id="bob", entity_type="unknown")
        assert bob is not None and [r["entity_type"] for r in bob.relationships] == ["company"]
        harbor = store.get(entity_id="harbor", entity_type="company")
        assert harbor is not None and sorted(r["entity_id"] for r in harbor.relationships) == ["alice", "bob"]

    def test_company_is_not_merged_into_a_person_that_won_the_upgrade(self, store, db, namespace):
        store.link_entities(entity="Dana", relation="buys_from", related_entity="Quay")
        sibling = EntityMemoryStore(config=EntityMemoryConfig(db=db, namespace=namespace))
        real_move = db.move_learning

        def sibling_upgrades_first(**kwargs):
            db.move_learning = real_move
            sibling.remember_about(entity="Quay", entity_type="person", facts=["is a person"])
            return real_move(**kwargs)

        db.move_learning = sibling_upgrades_first
        message = store.remember_about(entity="Quay", entity_type="company", facts=["sells fish"])
        db.move_learning = real_move
        assert message.startswith("Created company/quay"), message
        rows = db.get_learnings(learning_type="entity_memory", namespace=namespace, entity_id="quay")
        assert sorted(r["entity_type"] for r in rows) == ["company", "person"]
        assert _live(store, "quay", "company") == ["sells fish"]
        assert _live(store, "quay", "person") == ["is a person"]

    def test_forget_while_a_sibling_upgrades_the_note(self, store, db, namespace):
        store.link_entities(entity="Alice", relation="uses", related_entity="Dock")
        sibling = EntityMemoryStore(config=EntityMemoryConfig(db=db, namespace=namespace))
        real_modify = db.modify_learning
        fired = []

        def upgrade_then_modify(id, modify):
            if not fired:
                fired.append(True)
                sibling.remember_about(entity="Dock", entity_type="place", facts=["y"])
            return real_modify(id=id, modify=modify)

        db.modify_learning = upgrade_then_modify
        message = store.forget(entity="Dock")
        db.modify_learning = real_modify
        assert "no longer exists" not in message, message
        rows = db.get_learnings(learning_type="entity_memory", namespace=namespace, entity_id="dock")
        assert [r["entity_type"] for r in rows] == ["place"]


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

    async def test_harbor_row_with_a_foreign_id(self, adb, namespace, astore):
        await astore.aremember_about(entity="Harbor", entity_type="company", facts=["seed"])
        (row,) = await adb.get_learnings(learning_type="entity_memory", namespace=namespace)
        foreign_id = f"harbor_co_{namespace}"
        await adb.delete_learning(row["learning_id"])
        await adb.upsert_learning(
            id=foreign_id,
            learning_type="entity_memory",
            namespace=namespace,
            entity_id="harbor",
            entity_type="company",
            content=row["content"],
        )
        assert "no longer exists" not in await astore.aremember_about(
            entity="Harbor", entity_type="company", facts=["new"]
        )
        assert (await astore.alink_entities(entity="Harbor", relation="uses", related_entity="rust")).startswith(
            "Linked"
        )
        assert "Retired fact" in await astore.aforget(entity="Harbor", fact="seed")
        ids = {r["learning_id"] for r in await adb.get_learnings(learning_type="entity_memory", namespace=namespace)}
        assert foreign_id in ids and len(ids) == 2
        harbor = await astore.aget(entity_id="harbor", entity_type="company")
        assert harbor is not None
        assert [f["content"] for f in harbor.live_facts()] == ["new"]
        assert [r["entity_id"] for r in harbor.relationships] == ["rust"]

    async def test_concurrent_type_upgrade_keeps_every_fact(self, adb, namespace, astore):
        await astore.alink_entities(entity="radar", relation="uses", related_entity="rust")
        stores = [EntityMemoryStore(config=EntityMemoryConfig(db=adb, namespace=namespace)) for _ in range(WORKERS)]
        results = await asyncio.gather(
            *[
                s.aremember_about(entity="rust", entity_type="language", facts=[f"fact {i}"])
                for i, s in enumerate(stores)
            ]
        )
        assert all("no longer exists" not in r and "Failed" not in r for r in results), results
        rust = await astore.aget(entity_id="rust", entity_type="language")
        assert rust is not None
        assert sorted(str(f["content"]) for f in rust.live_facts()) == sorted(f"fact {i}" for i in range(WORKERS))
        rows = await adb.get_learnings(learning_type="entity_memory", namespace=namespace, entity_id="rust")
        assert [r["entity_type"] for r in rows] == ["language"]

    async def test_type_upgrade_of_a_deleted_note_does_not_resurrect(self, adb, namespace, astore):
        await astore.alink_entities(entity="radar", relation="uses", related_entity="rust")
        real_move = adb.move_learning

        async def delete_then_move(old_id, **kwargs):
            await adb.delete_learning(old_id)
            return await real_move(old_id=old_id, **kwargs)

        adb.move_learning = delete_then_move
        assert "no longer exists" in await astore.aremember_about(entity="rust", entity_type="language", facts=["x"])
        assert await adb.get_learnings(learning_type="entity_memory", namespace=namespace, entity_id="rust") == []

    async def test_link_whose_target_is_deleted_after_the_source_commit_leaves_no_edge(self, adb, namespace, astore):
        await astore.aremember_about(entity="radar", entity_type="project", facts=["base"])
        await astore.aremember_about(entity="sara", entity_type="person")
        real_modify = adb.modify_learning
        calls = []

        async def delete_target_on_second_call(id, modify):
            calls.append(id)
            if len(calls) == 2:
                await adb.delete_learning(id)
            return await real_modify(id=id, modify=modify)

        adb.modify_learning = delete_target_on_second_call
        message = await astore.alink_entities(entity="radar", relation="owned_by", related_entity="sara")
        adb.modify_learning = real_modify
        assert "no longer exists" in message and "taken back" in message
        radar = await astore.aget(entity_id="radar", entity_type="project")
        assert radar is not None and radar.relationships == []

    async def test_contended_link_target_keeps_every_edge(self, adb, namespace, astore):
        await astore.aremember_about(entity="hub", entity_type="project")
        stores = [EntityMemoryStore(config=EntityMemoryConfig(db=adb, namespace=namespace)) for _ in range(WORKERS)]
        await asyncio.gather(
            *[
                s.alink_entities(entity=f"tool {i}", relation="part_of", related_entity="hub")
                for i, s in enumerate(stores)
            ]
        )
        hub = await astore.aget(entity_id="hub", entity_type="project")
        assert hub is not None and len(hub.relationships) == WORKERS

    async def test_move_learning_merges_and_aborts_cleanly(self, adb, namespace):
        old_id, new_id = f"old_{uuid.uuid4().hex}", f"new_{uuid.uuid4().hex}"
        kwargs = dict(learning_type="entity_memory", namespace=namespace, entity_id="e", entity_type="t")
        await adb.create_learning(id=old_id, content={"a": 1}, **kwargs)
        assert await adb.move_learning(old_id=old_id, new_id=new_id, modify=lambda o, n: None, **kwargs) is None
        assert await adb.get_learning_by_id(old_id) is not None and await adb.get_learning_by_id(new_id) is None
        merged = await adb.move_learning(
            old_id=old_id, new_id=new_id, modify=lambda old, new: {**old, "new": new}, **kwargs
        )
        assert merged == {"a": 1, "new": None}
        assert await adb.get_learning_by_id(old_id) is None

    async def test_link_while_a_sibling_upgrades_the_far_end(self, adb, namespace, astore):
        await astore.alink_entities(entity="Alice", relation="knows", related_entity="Harbor")
        sibling = EntityMemoryStore(config=EntityMemoryConfig(db=adb, namespace=namespace))
        real_resolve = astore._aresolve_for_link
        calls = []

        async def resolve_then_upgrade(entity, **kw):
            out = await real_resolve(entity, **kw)
            calls.append(entity)
            if len(calls) == 2:
                await sibling.aremember_about(entity="Harbor", entity_type="company", facts=["ships boats"])
            return out

        astore._aresolve_for_link = resolve_then_upgrade
        message = await astore.alink_entities(entity="Bob", relation="works_at", related_entity="Harbor")
        assert message.startswith("Linked"), message
        rows = await adb.get_learnings(learning_type="entity_memory", namespace=namespace, entity_id="harbor")
        assert [r["entity_type"] for r in rows] == ["company"]
        bob = await astore.aget(entity_id="bob", entity_type="unknown")
        assert bob is not None and [r["entity_type"] for r in bob.relationships] == ["company"]

    async def test_forget_while_a_sibling_upgrades_the_note(self, adb, namespace, astore):
        await astore.alink_entities(entity="Alice", relation="uses", related_entity="Dock")
        sibling = EntityMemoryStore(config=EntityMemoryConfig(db=adb, namespace=namespace))
        real_modify = adb.modify_learning
        fired = []

        async def upgrade_then_modify(id, modify):
            if not fired:
                fired.append(True)
                await sibling.aremember_about(entity="Dock", entity_type="place", facts=["y"])
            return await real_modify(id=id, modify=modify)

        adb.modify_learning = upgrade_then_modify
        message = await astore.aforget(entity="Dock")
        adb.modify_learning = real_modify
        assert "no longer exists" not in message, message
        rows = await adb.get_learnings(learning_type="entity_memory", namespace=namespace, entity_id="dock")
        assert [r["entity_type"] for r in rows] == ["place"]

    async def test_company_is_not_merged_into_a_person_that_won_the_upgrade(self, adb, namespace, astore):
        await astore.alink_entities(entity="Dana", relation="buys_from", related_entity="Quay")
        sibling = EntityMemoryStore(config=EntityMemoryConfig(db=adb, namespace=namespace))
        real_move = adb.move_learning

        async def sibling_upgrades_first(**kwargs):
            adb.move_learning = real_move
            await sibling.aremember_about(entity="Quay", entity_type="person", facts=["is a person"])
            return await real_move(**kwargs)

        adb.move_learning = sibling_upgrades_first
        message = await astore.aremember_about(entity="Quay", entity_type="company", facts=["sells fish"])
        adb.move_learning = real_move
        assert message.startswith("Created company/quay"), message
        rows = await adb.get_learnings(learning_type="entity_memory", namespace=namespace, entity_id="quay")
        assert sorted(r["entity_type"] for r in rows) == ["company", "person"]
