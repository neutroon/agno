"""Entity memory writes are atomic per note.

A run reads a note, changes it and writes it back. These tests land another
writer between the run's read and its write (the fake db runs a hook right
before the run's create/modify call) and check that the run neither loses the
other writer's fact nor brings back a note that was deleted meanwhile.
"""

import copy
from typing import Any, Callable, Dict, List, Optional

import pytest

from agno.db.base import AsyncBaseDb
from agno.learn.config import EntityMemoryConfig
from agno.learn.stores.entity_memory import EntityMemoryStore

from .test_entity_memory_store import RecordingLearningDb


class LockingDb(RecordingLearningDb):
    """Recording fake plus the atomic pair; ``before_write`` fires once, just before it."""

    def __init__(self) -> None:
        super().__init__()
        self.before_write: Optional[Callable[[], None]] = None
        self.before_move: Optional[Callable[[], None]] = None

    # A real db hands back a fresh copy on every read; the base fake shares its row dicts, so an
    # in-place change of a read copy would leak into the stored row.
    def get_learning(self, **kwargs: Any) -> Any:
        return copy.deepcopy(super().get_learning(**kwargs))

    def get_learnings(self, **kwargs: Any) -> Any:
        return copy.deepcopy(super().get_learnings(**kwargs))

    def _fire(self) -> None:
        hook, self.before_write = self.before_write, None
        if hook is not None:
            hook()

    def create_learning(self, id: str, **kwargs: Any) -> bool:
        self._fire()
        if id in self.rows:
            return False
        self.upsert_learning(id, **kwargs)
        return True

    def modify_learning(self, id: str, modify: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]) -> Any:
        self._fire()
        row = self.rows.get(id)
        if row is None:
            return None
        updated = modify(copy.deepcopy(row["content"]))
        if updated is not None:
            row["content"] = updated
        return row["content"]

    def move_learning(
        self,
        old_id: str,
        new_id: str,
        learning_type: str,
        modify: Callable[[Dict[str, Any], Optional[Dict[str, Any]]], Optional[Dict[str, Any]]],
        **kwargs: Any,
    ) -> Any:
        hook, self.before_move = self.before_move, None
        if hook is not None:
            hook()
        old = self.rows.get(old_id)
        if old is None:
            return None
        existing = self.rows.get(new_id)
        merged = modify(copy.deepcopy(old["content"]), copy.deepcopy(existing["content"]) if existing else None)
        if merged is None:
            return None
        self.upsert_learning(new_id, learning_type=learning_type, content=merged, **kwargs)
        del self.rows[old_id]
        return merged


def _async_wrap(inner: LockingDb) -> AsyncBaseDb:
    class FakeAsyncDb(AsyncBaseDb):
        def __init__(self) -> None:
            pass

        async def get_learning(self, **kwargs: Any) -> Any:
            return inner.get_learning(**kwargs)

        async def get_learnings(self, **kwargs: Any) -> Any:
            return inner.get_learnings(**kwargs)

        async def upsert_learning(self, **kwargs: Any) -> None:
            inner.upsert_learning(**kwargs)

        async def delete_learning(self, id: str) -> bool:
            return inner.delete_learning(id)

        async def create_learning(self, **kwargs: Any) -> bool:
            return inner.create_learning(**kwargs)

        async def modify_learning(self, id: str, modify: Any) -> Any:
            return inner.modify_learning(id, modify)

        async def move_learning(self, **kwargs: Any) -> Any:
            return inner.move_learning(**kwargs)

    FakeAsyncDb.__abstractmethods__ = frozenset()  # type: ignore[attr-defined]
    return FakeAsyncDb()


@pytest.fixture
def db() -> LockingDb:
    return LockingDb()


@pytest.fixture
def other(db: LockingDb) -> EntityMemoryStore:
    """The concurrent writer: another run on the same db."""
    return EntityMemoryStore(config=EntityMemoryConfig(db=db))  # type: ignore[arg-type]


@pytest.fixture
def store(db: LockingDb) -> EntityMemoryStore:
    return EntityMemoryStore(config=EntityMemoryConfig(db=db))  # type: ignore[arg-type]


@pytest.fixture
def astore(db: LockingDb) -> EntityMemoryStore:
    return EntityMemoryStore(config=EntityMemoryConfig(db=_async_wrap(db)))


def _facts(s: EntityMemoryStore, entity_id: str, entity_type: str = "project") -> List[str]:
    entity = s.get(entity_id=entity_id, entity_type=entity_type)
    assert entity is not None
    return sorted(str(f["content"]) for f in entity.live_facts())


def _delete_row(db: LockingDb, entity_id: str, entity_type: str = "project") -> None:
    (row_id,) = [k for k, r in db.rows.items() if r["entity_id"] == entity_id and r["entity_type"] == entity_type]
    db.delete_learning(row_id)


class TestConcurrentSavesKeepBothFacts:
    def test_remember_about(self, db: LockingDb, store: EntityMemoryStore, other: EntityMemoryStore) -> None:
        store.remember_about(entity="radar", entity_type="project", facts=["base"])
        db.before_write = lambda: other.remember_about(entity="radar", entity_type="project", facts=["from other run"])
        store.remember_about(entity="radar", entity_type="project", facts=["from this run"])
        assert _facts(store, "radar") == ["base", "from other run", "from this run"]

    async def test_aremember_about(self, db: LockingDb, astore: EntityMemoryStore, other: EntityMemoryStore) -> None:
        await astore.aremember_about(entity="radar", entity_type="project", facts=["base"])
        db.before_write = lambda: other.remember_about(entity="radar", entity_type="project", facts=["from other run"])
        await astore.aremember_about(entity="radar", entity_type="project", facts=["from this run"])
        assert _facts(other, "radar") == ["base", "from other run", "from this run"]

    def test_same_fact_from_both_runs_is_stored_once(
        self, db: LockingDb, store: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        store.remember_about(entity="radar", entity_type="project", facts=["base"])
        db.before_write = lambda: other.remember_about(entity="radar", entity_type="project", facts=["same fact"])
        store.remember_about(entity="radar", entity_type="project", facts=["same fact"])
        assert _facts(store, "radar") == ["base", "same fact"]

    def test_link_entities(self, db: LockingDb, store: EntityMemoryStore, other: EntityMemoryStore) -> None:
        store.remember_about(entity="radar", entity_type="project", facts=["base"])
        store.remember_about(entity="sara", entity_type="person")
        db.before_write = lambda: other.remember_about(entity="radar", entity_type="project", facts=["from other run"])
        message = store.link_entities(entity="radar", relation="owned_by", related_entity="sara")
        assert message.startswith("Linked")
        radar = store.get(entity_id="radar", entity_type="project")
        assert radar is not None
        assert [r["entity_id"] for r in radar.relationships] == ["sara"]
        assert _facts(store, "radar") == ["base", "from other run"]

    async def test_alink_entities(self, db: LockingDb, astore: EntityMemoryStore, other: EntityMemoryStore) -> None:
        other.remember_about(entity="radar", entity_type="project", facts=["base"])
        other.remember_about(entity="sara", entity_type="person")
        db.before_write = lambda: other.remember_about(entity="radar", entity_type="project", facts=["from other run"])
        assert (await astore.alink_entities(entity="radar", relation="owned_by", related_entity="sara")).startswith(
            "Linked"
        )
        radar = other.get(entity_id="radar", entity_type="project")
        assert radar is not None and len(radar.relationships) == 1
        assert _facts(other, "radar") == ["base", "from other run"]

    def test_forget_retires_on_the_fresh_copy(
        self, db: LockingDb, store: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        store.remember_about(entity="radar", entity_type="project", facts=["old plan", "keep me"])
        db.before_write = lambda: other.remember_about(entity="radar", entity_type="project", facts=["from other run"])
        assert "Retired fact" in store.forget(entity="radar", fact="old plan")
        assert _facts(store, "radar") == ["from other run", "keep me"]

    async def test_aforget(self, db: LockingDb, astore: EntityMemoryStore, other: EntityMemoryStore) -> None:
        other.remember_about(entity="radar", entity_type="project", facts=["old plan", "keep me"])
        db.before_write = lambda: other.remember_about(entity="radar", entity_type="project", facts=["from other run"])
        assert "Retired fact" in await astore.aforget(entity="radar", fact="old plan")
        assert _facts(other, "radar") == ["from other run", "keep me"]


class TestSaveAfterDeleteDoesNotResurrect:
    def test_remember_about(self, db: LockingDb, store: EntityMemoryStore) -> None:
        store.remember_about(entity="radar", entity_type="project", facts=["base"])
        db.before_write = lambda: _delete_row(db, "radar")
        message = store.remember_about(entity="radar", entity_type="project", facts=["too late"])
        assert "no longer exists" in message
        assert db.rows == {}

    async def test_aremember_about(self, db: LockingDb, astore: EntityMemoryStore) -> None:
        await astore.aremember_about(entity="radar", entity_type="project", facts=["base"])
        db.before_write = lambda: _delete_row(db, "radar")
        message = await astore.aremember_about(entity="radar", entity_type="project", facts=["too late"])
        assert "no longer exists" in message
        assert db.rows == {}

    def test_link_entities(self, db: LockingDb, store: EntityMemoryStore) -> None:
        store.remember_about(entity="radar", entity_type="project")
        store.remember_about(entity="sara", entity_type="person")
        db.before_write = lambda: _delete_row(db, "radar")
        message = store.link_entities(entity="radar", relation="owned_by", related_entity="sara")
        assert "no longer exists" in message
        assert [r["entity_id"] for r in db.rows.values()] == ["sara"]

    async def test_alink_entities(self, db: LockingDb, astore: EntityMemoryStore, other: EntityMemoryStore) -> None:
        other.remember_about(entity="radar", entity_type="project")
        other.remember_about(entity="sara", entity_type="person")
        db.before_write = lambda: _delete_row(db, "radar")
        message = await astore.alink_entities(entity="radar", relation="owned_by", related_entity="sara")
        assert "no longer exists" in message
        assert [r["entity_id"] for r in db.rows.values()] == ["sara"]

    def test_forget(self, db: LockingDb, store: EntityMemoryStore) -> None:
        store.remember_about(entity="radar", entity_type="project", facts=["old plan"])
        db.before_write = lambda: _delete_row(db, "radar")
        assert "no longer exists" in store.forget(entity="radar", fact="old plan")
        assert db.rows == {}

    async def test_aforget(self, db: LockingDb, astore: EntityMemoryStore, other: EntityMemoryStore) -> None:
        other.remember_about(entity="radar", entity_type="project", facts=["old plan"])
        db.before_write = lambda: _delete_row(db, "radar")
        assert "no longer exists" in await astore.aforget(entity="radar")
        assert db.rows == {}

    def test_a_later_run_may_create_the_note_again(self, db: LockingDb, store: EntityMemoryStore) -> None:
        store.remember_about(entity="radar", entity_type="project", facts=["base"])
        _delete_row(db, "radar")
        assert "no longer exists" not in store.remember_about(entity="radar", entity_type="project", facts=["fresh"])
        assert _facts(store, "radar") == ["fresh"]

    def test_the_old_row_is_not_resurrected_by_a_type_upgrade(self, db: LockingDb, store: EntityMemoryStore) -> None:
        store.link_entities(entity="radar", relation="uses", related_entity="rust")
        db.before_write = lambda: _delete_row(db, "rust", "unknown")
        assert "no longer exists" in store.remember_about(entity="rust", entity_type="language", facts=["fast"])
        assert all(r["entity_id"] != "rust" for r in db.rows.values())


class TestNewNoteRace:
    def test_remember_about_merges_into_the_note_created_meanwhile(
        self, db: LockingDb, store: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        db.before_write = lambda: other.remember_about(entity="radar", entity_type="project", facts=["from other run"])
        message = store.remember_about(entity="radar", entity_type="project", facts=["from this run"])
        assert message.startswith("Updated") or "radar" in message
        assert len(db.rows) == 1
        assert _facts(store, "radar") == ["from other run", "from this run"]

    async def test_aremember_about(self, db: LockingDb, astore: EntityMemoryStore, other: EntityMemoryStore) -> None:
        db.before_write = lambda: other.remember_about(entity="radar", entity_type="project", facts=["from other run"])
        await astore.aremember_about(entity="radar", entity_type="project", facts=["from this run"])
        assert len(db.rows) == 1
        assert _facts(other, "radar") == ["from other run", "from this run"]

    def test_link_merges_into_an_end_created_meanwhile(
        self, db: LockingDb, store: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        db.before_write = lambda: other.link_entities(entity="radar", relation="uses", related_entity="go")
        assert store.link_entities(entity="radar", relation="uses", related_entity="rust").startswith("Linked")
        radar = store.get(entity_id="radar", entity_type="unknown")
        assert radar is not None
        assert sorted(r["entity_id"] for r in radar.relationships) == ["go", "rust"]


class TestDbsWithoutTheAtomicPairKeepWorking:
    def test_plain_db_still_saves(self) -> None:
        plain = RecordingLearningDb()
        store = EntityMemoryStore(config=EntityMemoryConfig(db=plain))  # type: ignore[arg-type]
        store.remember_about(entity="radar", entity_type="project", facts=["a"])
        store.remember_about(entity="radar", entity_type="project", facts=["b"])
        assert _facts(store, "radar") == ["a", "b"]

    def test_base_db_without_the_pair_falls_back_to_a_blind_save(self, db: LockingDb) -> None:
        from agno.db.base import BaseDb

        class StubDb(BaseDb):
            def __init__(self) -> None:
                pass

            def get_learning(self, **kwargs: Any) -> Any:
                return db.get_learning(**kwargs)

            def get_learnings(self, **kwargs: Any) -> Any:
                return db.get_learnings(**kwargs)

            def upsert_learning(self, **kwargs: Any) -> None:
                db.upsert_learning(**kwargs)

            def delete_learning(self, id: str) -> bool:
                return db.delete_learning(id)

        StubDb.__abstractmethods__ = frozenset()  # type: ignore[attr-defined]
        store = EntityMemoryStore(config=EntityMemoryConfig(db=StubDb()))
        store.remember_about(entity="radar", entity_type="project", facts=["a"])
        store.remember_about(entity="radar", entity_type="project", facts=["b"])
        assert _facts(store, "radar") == ["a", "b"]
        # The type upgrade still replaces the old row.
        store.link_entities(entity="radar", relation="uses", related_entity="rust")
        store.remember_about(entity="rust", entity_type="language", facts=["fast"])
        assert [r["entity_type"] for r in db.rows.values() if r["entity_id"] == "rust"] == ["language"]

    def test_not_implemented_inside_the_callback_is_not_a_missing_feature(
        self, db: LockingDb, store: EntityMemoryStore
    ) -> None:
        store.remember_about(entity="radar", entity_type="project", facts=["a"])
        entity = store.get(entity_id="radar", entity_type="project")
        assert entity is not None
        (row_id,) = db.rows

        def reapply(fresh: Any) -> Any:
            raise NotImplementedError

        status = store._commit_entity(entity=entity, existed_key=row_id, reapply=reapply)
        assert status == "failed"
        assert _facts(store, "radar") == ["a"]


def _rekey(db: LockingDb, entity_id: str, entity_type: str, new_id: str) -> None:
    (old_id,) = [k for k, r in db.rows.items() if r["entity_id"] == entity_id and r["entity_type"] == entity_type]
    row = db.rows.pop(old_id)
    row["learning_id"] = new_id
    db.rows[new_id] = row


class TestRowsStoredUnderAnotherId:
    """_resolve reaches rows whose id is not the key this store computes (external writers)."""

    def _seed(self, db: LockingDb, store: EntityMemoryStore) -> None:
        store.remember_about(entity="Harbor", entity_type="company", facts=["seed"])
        _rekey(db, "harbor", "company", "harbor_co_global")

    def test_remember_about(self, db: LockingDb, store: EntityMemoryStore) -> None:
        self._seed(db, store)
        message = store.remember_about(entity="Harbor", entity_type="company", facts=["new fact"])
        assert "no longer exists" not in message
        assert list(db.rows) == ["harbor_co_global"]
        assert _facts(store, "harbor", "company") == ["new fact", "seed"]

    async def test_aremember_about(self, db: LockingDb, astore: EntityMemoryStore, store: EntityMemoryStore) -> None:
        self._seed(db, store)
        message = await astore.aremember_about(entity="Harbor", entity_type="company", facts=["new fact"])
        assert "no longer exists" not in message
        assert list(db.rows) == ["harbor_co_global"]
        assert _facts(store, "harbor", "company") == ["new fact", "seed"]

    def test_forget(self, db: LockingDb, store: EntityMemoryStore) -> None:
        self._seed(db, store)
        assert "Retired fact" in store.forget(entity="Harbor", fact="seed")
        assert list(db.rows) == ["harbor_co_global"]
        assert _facts(store, "harbor", "company") == []

    async def test_aforget(self, db: LockingDb, astore: EntityMemoryStore, store: EntityMemoryStore) -> None:
        self._seed(db, store)
        assert "Retired fact" in await astore.aforget(entity="Harbor", fact="seed")
        assert list(db.rows) == ["harbor_co_global"]
        assert _facts(store, "harbor", "company") == []

    def test_link_writes_the_row_and_the_far_edge_is_repaired_and_detached(
        self, db: LockingDb, store: EntityMemoryStore
    ) -> None:
        self._seed(db, store)
        store.remember_about(entity="sara", entity_type="person")
        message = store.link_entities(entity="Harbor", relation="run_by", related_entity="sara")
        assert message.startswith("Linked"), message
        assert sorted(db.rows) == sorted(["harbor_co_global", next(k for k in db.rows if k != "harbor_co_global")])
        harbor = store.get(entity_id="harbor", entity_type="company")
        assert harbor is not None and [r["entity_id"] for r in harbor.relationships] == ["sara"]
        # forgetting the edge on the far end detaches it from the row with the other id
        sara = store.get(entity_id="sara", entity_type="person")
        assert sara is not None and [r["entity_id"] for r in sara.relationships] == ["harbor"]
        store.forget(entity="Harbor", fact="run_by")
        sara = store.get(entity_id="sara", entity_type="person")
        assert sara is not None and sara.relationships == []

    async def test_alink(self, db: LockingDb, astore: EntityMemoryStore, store: EntityMemoryStore) -> None:
        self._seed(db, store)
        store.remember_about(entity="sara", entity_type="person")
        message = await astore.alink_entities(entity="sara", relation="runs", related_entity="Harbor")
        assert message.startswith("Linked"), message
        harbor = store.get(entity_id="harbor", entity_type="company")
        assert harbor is not None and [r["entity_id"] for r in harbor.relationships] == ["sara"]
        assert "harbor_co_global" in db.rows and len(db.rows) == 2


class TestTypeUpgradeIsAtomic:
    def _upgrade_setup(self, store: EntityMemoryStore) -> None:
        store.link_entities(entity="radar", relation="uses", related_entity="rust")

    def _rust_rows(self, db: LockingDb) -> List[str]:
        return sorted(r["entity_type"] for r in db.rows.values() if r["entity_id"] == "rust")

    def test_a_sibling_upgrade_in_flight_keeps_both_facts(
        self, db: LockingDb, store: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        self._upgrade_setup(store)
        db.before_move = lambda: other.remember_about(entity="rust", entity_type="language", facts=["from other"])
        message = store.remember_about(entity="rust", entity_type="language", facts=["from this"])
        assert "no longer exists" not in message
        assert self._rust_rows(db) == ["language"]
        assert _facts(store, "rust", "language") == ["from other", "from this"]

    async def test_a_sibling_upgrade_in_flight_keeps_both_facts_async(
        self, db: LockingDb, astore: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        self._upgrade_setup(other)
        db.before_move = lambda: other.remember_about(entity="rust", entity_type="language", facts=["from other"])
        message = await astore.aremember_about(entity="rust", entity_type="language", facts=["from this"])
        assert "no longer exists" not in message
        assert self._rust_rows(db) == ["language"]
        assert _facts(other, "rust", "language") == ["from other", "from this"]

    def test_a_new_row_that_appears_first_is_merged_not_overwritten(
        self, db: LockingDb, store: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        self._upgrade_setup(store)

        def other_creates_the_language_row() -> None:
            # A note typed language appears while the unknown one still exists.
            other.db.upsert_learning(  # type: ignore[union-attr]
                id=store._build_entity_db_id("rust", "language", "global"),
                learning_type="entity_memory",
                entity_id="rust",
                entity_type="language",
                namespace="global",
                content={
                    "entity_id": "rust",
                    "entity_type": "language",
                    "name": "rust",
                    "facts": [{"id": "zz", "content": "memory safe"}],
                    "namespace": "global",
                },
            )

        db.before_move = other_creates_the_language_row
        store.remember_about(entity="rust", entity_type="language", facts=["fast"])
        assert self._rust_rows(db) == ["language"]
        assert _facts(store, "rust", "language") == ["fast", "memory safe"]
        language = store.get(entity_id="rust", entity_type="language")
        assert language is not None and [r["entity_id"] for r in language.relationships] == ["radar"]

    def test_deleted_mid_flight_does_not_resurrect(self, db: LockingDb, store: EntityMemoryStore) -> None:
        self._upgrade_setup(store)
        db.before_move = lambda: _delete_row(db, "rust", "unknown")
        assert "no longer exists" in store.remember_about(entity="rust", entity_type="language", facts=["fast"])
        assert self._rust_rows(db) == []

    async def test_deleted_mid_flight_does_not_resurrect_async(
        self, db: LockingDb, astore: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        self._upgrade_setup(other)
        db.before_move = lambda: _delete_row(db, "rust", "unknown")
        assert "no longer exists" in await astore.aremember_about(entity="rust", entity_type="language", facts=["fast"])
        assert self._rust_rows(db) == []

    def test_far_edges_are_repaired_after_the_move(self, db: LockingDb, store: EntityMemoryStore) -> None:
        self._upgrade_setup(store)
        store.remember_about(entity="rust", entity_type="language", facts=["fast"])
        radar = store.get(entity_id="radar", entity_type="unknown")
        assert radar is not None and [r["entity_type"] for r in radar.relationships] == ["language"]


class TestLinkHalfWrite:
    def _arm_target_delete(self, db: LockingDb, entity_id: str, entity_type: str) -> None:
        # The first write (the source end) arms the delete that lands before the second.
        db.before_write = lambda: setattr(db, "before_write", lambda: _delete_row(db, entity_id, entity_type))

    def test_target_deleted_after_the_source_commit(self, db: LockingDb, store: EntityMemoryStore) -> None:
        store.remember_about(entity="radar", entity_type="project", facts=["base"])
        store.remember_about(entity="sara", entity_type="person")
        self._arm_target_delete(db, "sara", "person")
        store.entity_updated = False
        message = store.link_entities(entity="radar", relation="owned_by", related_entity="sara")
        assert "no longer exists" in message and "taken back" in message
        assert not message.startswith("Linked")
        radar = store.get(entity_id="radar", entity_type="project")
        assert radar is not None and radar.relationships == []
        assert _facts(store, "radar") == ["base"]
        assert store.entity_updated is False

    async def test_target_deleted_after_the_source_commit_async(
        self, db: LockingDb, astore: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        other.remember_about(entity="radar", entity_type="project", facts=["base"])
        other.remember_about(entity="sara", entity_type="person")
        self._arm_target_delete(db, "sara", "person")
        message = await astore.alink_entities(entity="radar", relation="owned_by", related_entity="sara")
        assert "no longer exists" in message and "taken back" in message
        radar = other.get(entity_id="radar", entity_type="project")
        assert radar is not None and radar.relationships == []

    def test_an_edge_that_was_already_there_is_kept(self, db: LockingDb, store: EntityMemoryStore) -> None:
        store.remember_about(entity="radar", entity_type="project")
        store.remember_about(entity="sara", entity_type="person")
        assert store.link_entities(entity="radar", relation="owned_by", related_entity="sara").startswith("Linked")
        self._arm_target_delete(db, "sara", "person")
        message = store.link_entities(entity="radar", relation="owned_by", related_entity="sara")
        assert "no longer exists" in message
        radar = store.get(entity_id="radar", entity_type="project")
        assert radar is not None and len(radar.relationships) == 1

    def test_contended_target_keeps_every_change(
        self, db: LockingDb, store: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        store.remember_about(entity="radar", entity_type="project")
        store.remember_about(entity="sara", entity_type="person")
        db.before_write = lambda: setattr(
            db,
            "before_write",
            lambda: other.remember_about(entity="sara", entity_type="person", facts=["from other run"]),
        )
        assert store.link_entities(entity="radar", relation="owned_by", related_entity="sara").startswith("Linked")
        assert _facts(store, "sara", "person") == ["from other run"]
        sara = store.get(entity_id="sara", entity_type="person")
        assert sara is not None and [r["entity_id"] for r in sara.relationships] == ["radar"]


class TestForgetReportsOnlyWhatWasSaved:
    def test_forget_that_the_fresh_copy_no_longer_needs(
        self, db: LockingDb, store: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        store.remember_about(entity="radar", entity_type="project", facts=["old plan", "keep me"])
        db.before_write = lambda: other.forget(entity="radar", fact="old plan")
        store.entity_updated = False
        message = store.forget(entity="radar", fact="old plan")
        assert "Retired fact" not in message
        assert store.entity_updated is False
        assert _facts(store, "radar") == ["keep me"]

    async def test_aforget(self, db: LockingDb, astore: EntityMemoryStore, other: EntityMemoryStore) -> None:
        other.remember_about(entity="radar", entity_type="project", facts=["old plan", "keep me"])
        db.before_write = lambda: other.forget(entity="radar", fact="old plan")
        astore.entity_updated = False
        message = await astore.aforget(entity="radar", fact="old plan")
        assert "Retired fact" not in message
        assert astore.entity_updated is False


class TestSiblingUpgradeBetweenResolveAndCommit:
    """An "unknown" note that a sibling run upgrades is not a deleted note."""

    def _rows(self, db: LockingDb, entity_id: str) -> List[str]:
        return sorted(r["entity_type"] for r in db.rows.values() if r["entity_id"] == entity_id)

    def test_link_records_the_edge_with_the_real_far_type(
        self, db: LockingDb, store: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        store.link_entities(entity="Alice", relation="knows", related_entity="Harbor")
        db.before_write = lambda: other.remember_about(entity="Harbor", entity_type="company", facts=["ships boats"])
        message = store.link_entities(entity="Bob", relation="works_at", related_entity="Harbor")
        assert message.startswith("Linked"), message
        assert self._rows(db, "harbor") == ["company"]
        bob = store.get(entity_id="bob", entity_type="unknown")
        assert bob is not None
        assert [(r["entity_id"], r["entity_type"]) for r in bob.relationships] == [("harbor", "company")]
        harbor = store.get(entity_id="harbor", entity_type="company")
        assert harbor is not None
        assert sorted(r["entity_id"] for r in harbor.relationships) == ["alice", "bob"]
        assert _facts(store, "harbor", "company") == ["ships boats"]

    async def test_alink_records_the_edge_with_the_real_far_type(
        self, db: LockingDb, astore: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        other.link_entities(entity="Alice", relation="knows", related_entity="Harbor")
        db.before_write = lambda: other.remember_about(entity="Harbor", entity_type="company", facts=["ships boats"])
        message = await astore.alink_entities(entity="Bob", relation="works_at", related_entity="Harbor")
        assert message.startswith("Linked"), message
        assert self._rows(db, "harbor") == ["company"]
        bob = other.get(entity_id="bob", entity_type="unknown")
        assert bob is not None and [r["entity_type"] for r in bob.relationships] == ["company"]

    def test_forget_racing_an_upgrade_succeeds(
        self, db: LockingDb, store: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        store.link_entities(entity="Alice", relation="uses", related_entity="Dock")
        store.remember_about(entity="Dock", entity_type="place", facts=["x"])
        # a second unknown placeholder cycle: link again so a fresh unknown dock exists
        _delete_row(db, "dock", "place")
        store.link_entities(entity="Alice", relation="uses", related_entity="Dock")
        db.before_write = lambda: other.remember_about(entity="Dock", entity_type="place", facts=["y"])
        message = store.forget(entity="Dock")
        assert "no longer exists" not in message, message
        assert self._rows(db, "dock") == ["place"]

    async def test_aforget_racing_an_upgrade_succeeds(
        self, db: LockingDb, astore: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        other.link_entities(entity="Alice", relation="uses", related_entity="Dock")
        db.before_write = lambda: other.remember_about(entity="Dock", entity_type="place", facts=["y"])
        message = await astore.aforget(entity="Dock")
        assert "no longer exists" not in message, message
        assert self._rows(db, "dock") == ["place"]

    def test_the_loser_of_two_concurrent_upgrades_keeps_its_own_type(
        self, db: LockingDb, store: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        store.link_entities(entity="radar", relation="uses", related_entity="rust")
        db.before_move = lambda: other.remember_about(entity="rust", entity_type="tool", facts=["from winner"])
        message = store.remember_about(entity="rust", entity_type="language", facts=["from loser"])
        assert "no longer exists" not in message, message
        assert self._rows(db, "rust") == ["language", "tool"]
        assert _facts(store, "rust", "tool") == ["from winner"]
        assert _facts(store, "rust", "language") == ["from loser"]

    def test_company_is_not_merged_into_a_person(
        self, db: LockingDb, store: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        store.link_entities(entity="Dana", relation="buys_from", related_entity="Quay")
        db.before_move = lambda: other.remember_about(entity="Quay", entity_type="person", facts=["is a person"])
        message = store.remember_about(entity="Quay", entity_type="company", facts=["sells fish"])
        assert message.startswith("Created") or "company/quay" in message, message
        assert self._rows(db, "quay") == ["company", "person"]
        assert _facts(store, "quay", "company") == ["sells fish"]
        assert _facts(store, "quay", "person") == ["is a person"]

    async def test_company_is_not_merged_into_a_person_async(
        self, db: LockingDb, astore: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        other.link_entities(entity="Dana", relation="buys_from", related_entity="Quay")
        db.before_move = lambda: other.remember_about(entity="Quay", entity_type="person", facts=["is a person"])
        message = await astore.aremember_about(entity="Quay", entity_type="company", facts=["sells fish"])
        assert "Updated person/quay" not in message, message
        assert self._rows(db, "quay") == ["company", "person"]
        assert _facts(other, "quay", "company") == ["sells fish"]
        assert _facts(other, "quay", "person") == ["is a person"]

    def test_a_link_to_a_note_upgraded_to_several_types_is_reported(
        self, db: LockingDb, store: EntityMemoryStore, other: EntityMemoryStore
    ) -> None:
        store.link_entities(entity="radar", relation="uses", related_entity="rust")

        def two_upgrades() -> None:
            other.remember_about(entity="rust", entity_type="tool", facts=["a"])
            other.remember_about(entity="rust", entity_type="language", facts=["b"])

        store.link_entities(entity="Zed", relation="knows", related_entity="Quay")
        db.before_write = two_upgrades
        message = store.link_entities(entity="Quay", relation="sells_to", related_entity="Zed")
        assert "Linked" in message or "more than one type" in message

    def test_retype_only_touches_unknown_edges(self, store: EntityMemoryStore) -> None:
        store.remember_about(entity="Harbor", entity_type="company")
        store.remember_about(entity="Harbor", entity_type="project")
        far = store.get(entity_id="harbor", entity_type="project")
        company = store.get(entity_id="harbor", entity_type="company")
        assert far is not None and company is not None
        far.add_relationship("harbor", "same_as", entity_type="project")
        far.add_relationship("harbor", "maybe", entity_type="unknown")
        assert store._retype_edges(far, company) is True
        assert sorted((r["relation"], r["entity_type"]) for r in far.relationships) == [
            ("maybe", "company"),
            ("same_as", "project"),
        ]
